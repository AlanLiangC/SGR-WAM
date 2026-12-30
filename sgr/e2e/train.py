"""Verify the full sharded optimizer, run closed-loop monitoring and fit SGR-WAM."""

import argparse
import gc
import math
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

from ..feedback import RELEASE, manifest_hash
from ..gpu import Memory
from . import RUN, digest, read, write
from . import checkpoint as ck
from .checks import (
    check_batch,
    compatibility,
    count,
    decision_paths,
    gradients,
    paths,
    require,
)
from .data import Data
from .engine import Plan, seed_update, update, validate
from .evaluate import references, rollout_panel
from .network import Model
from .optim import ShardedAdam
from .policy import check_policy
from .sim import CONF
from .status import Status

PROOF = RUN / "checks/accepted.json"
STATES = RUN / "checkpoints"


def timing(device):
    torch.cuda.synchronize(device)
    return time.monotonic()


def switch(model, opt, data, phase):
    opt.release()
    if phase == "joint":
        data.cache_video(None)
    elif data.device_bank is None:
        data.cache_video(model.core.device)
    gc.collect()
    torch.cuda.empty_cache()
    model.configure(phase)
    opt.activate()
    opt.zero()


def overfit(model, data, opt):
    """Repeat the identical images, history, commands and noise on each iteration."""
    seed = 11111 + data.rank
    dev = model.core.device
    b, _ = data.train_batch(33, 0, 1, model.config["micro"] - 2, 1, dev)
    log = []
    # Use the same LR warmup shape as the full job. Scale the peak for the
    # smaller effective batch and test the very same noise and inputs throughout.
    peak = math.sqrt(
        len(b["q"]) / (model.config["ordinary"] + 2 * model.config["per_kind"])
    )
    for i in range(17):
        seed_update(seed, dev)
        opt.zero()
        loss, values = model(b, proportion=1.0)
        loss.backward()
        factor = (
            peak
            * min(1, (i + 1) / 4)
            * (0.55 + 0.45 * math.cos(math.pi * max(0, i - 3) / 13))
        )
        norm = opt.step({k: v * factor for k, v in model.config["lr"].items()})
        stats = torch.stack((loss.detach(), values[1], values[2], values[-2], norm))
        dist.all_reduce(stats)
        log.append((stats / data.world).tolist())
        if not data.rank:
            print("Identical batch", i, log[-1], flush=True)
    require(
        all(log[-1][k] < log[0][k] for k in (0, 1, 3)),
        "Fixed-batch total, action and retry losses must all decrease",
    )
    return log


class Job:
    def __init__(self, command, rank, world, device, status):
        self.rank, self.world, self.device, self.status = rank, world, device, status
        self.config = c = read(CONF)
        require(world == c["world"], "Wrong number of GPUs")
        if not 2 < c["micro"] <= 32:
            raise ValueError(
                "The verification batch must include an ordinary command and two reset controls"
            )
        self.details = ck.identity()
        self.key = manifest_hash(self.details)
        if command in ("train", "resume") and (
            not PROOF.exists()
            or read(PROOF)["key"] != self.key
            or not read(PROOF)["passed"]
        ):
            raise ValueError(
                "First pass the full eight-GPU preflight with this code and configuration"
            )
        if command in ("verify", "train") and (
            (RUN / "run.json").exists() or ck.latest(STATES)
        ):
            raise FileExistsError(
                "Refusing to replace an existing training run. Use resume."
            )
        self.memory = Memory(device)
        if command in ("verify", "train"):
            self.status.set(
                state="running",
                phase="verify",
                step=0,
                evaluating="加载发布权重和已核验的训练数据",
                error=None,
            )
        self.say("Loading checked release, controls and latents")
        seed_update(c["seed"], device)
        self.model = Model(device, c)
        seed_update(c["seed"] + rank, device)
        self.opt = ShardedAdam(self.model.parts(), c, rank, world)
        self.data = Data(rank, world, c["seed"])
        self.plan = Plan(c, self.data.sizes)
        self.initial = ck.replica(self.model, world)
        self.say("Plan", self.plan.description(), count(self.model))
        self.status.start(self.plan)
        self.step = 0
        self.active = None

    def say(self, *args):
        if not self.rank:
            print(*args, flush=True)

    def phase(self, name):
        if self.active != name:
            switch(self.model, self.opt, self.data, name)
            self.active = name
            self.say(
                "Stage",
                name,
                "optimizer groups",
                list(self.opt.active),
                local_parameters(self.opt),
            )

    def evaluate(self, tag, mode, *, panel="monitor", step=None):
        if step is None:
            step = self.step
        if mode == "release":
            require(
                ck.replica(self.model, self.world) == self.initial,
                "Baseline is no longer the release",
            )
            weights = RELEASE
        else:
            weights = manifest_hash(
                {
                    "mode": mode,
                    "step": step,
                    "replica": ck.replica(self.model, self.world),
                    "substeps": self.config["substeps"],
                }
            )
        label = {
            "release": "原版 FastWAM",
            "common": "统一时钟",
            "rolling": "滚动去噪",
            "guarded": "空间校正与停滞恢复",
            "guarded_release": "原版 FastWAM 加空间校正与停滞恢复",
            "no_semantic": "关闭语义输入",
        }[mode]
        self.status.event(
            f"第 {step} 步，{label}，{'固定评测组' if panel == 'monitor' else '独立复测组'}"
        )
        spec = self.config[panel]
        count = 50 if spec["tasks"] == "all" else len(spec["tasks"])
        self.status.set(active_panel={"tag": tag, "total": count * spec["count"]})
        start = time.monotonic()
        result = rollout_panel(
            self.model, tag, panel, mode, step, weights, self.rank, self.world
        )
        self.model.configure(self.model.phase)
        self.status.set(active_panel=None)
        self.say("Evaluation seconds", round(time.monotonic() - start, 2))
        return result

    def validate(self):
        self.status.event(f"第 {self.step} 步，核验留出动作、恢复动作和接触判断")
        result = validate(self.model, self.data)
        result["step"] = self.step
        self.say("Validation", result)
        self.status.set(validation=result)
        return result

    def probe(self):
        if PROOF.exists() and read(PROOF)["key"] == self.key and read(PROOF)["passed"]:
            self.say("Preflight previously accepted", self.key)
            return
        references(self.config, "monitor")
        references(self.config, "heldout")
        self.status.set(evaluating="检查因果遮罩、原版一致性和反向传播")
        model, data, opt = self.model, self.data, self.opt
        c = self.config
        # These probes run in a separate process. None of their parameter
        # updates or optimizer moments are ever used to start the actual run.
        batch, aux = check_batch(data, c["micro"], self.device)
        parity = compatibility(model, batch)
        policy = check_policy(model)
        parity["paths"] = paths(model, batch)
        parity["paths"].update(decision_paths(model, data))
        gradient = gradients(model, batch, aux)
        del batch, aux
        self.say("Checks", parity, policy, gradient)
        ck.barrier(self.world)
        self.phase("warm")
        memory = self.memory.report(50)
        self.status.set(memory=memory)
        val = self.validate()
        original = self.evaluate("release", "release")
        initial = self.evaluate("initial", "rolling")
        self.status.set(
            state="running", evaluating="八卡试跑，逐阶段核对参数更新与显存"
        )
        tests = []
        for phase in self.plan.phases[:3]:
            self.phase(phase.name)
            before = ck.replica(model, self.world)
            start = timing(self.device)
            row = update(model, opt, data, self.plan, phase.start, inspect=True)
            row["elapsed"] = timing(self.device) - start
            row["memory"] = self.memory.report(50)
            row["phase"] = phase.name
            tests.append(row)
            self.status.set(memory=row["memory"])
            self.say("Trial", phase.name, row)
            require(before != ck.replica(model, self.world), "No parameter update")
        self.status.set(evaluating="验证完整优化器断点和下一步的数值一致性")
        # The test checkpoint is stored outside the production checkpoint tree.
        scratch = RUN / "checks" / ("replay-" + self.key[:16])
        scratch_step = phase.start + 1
        previous = ck.latest(scratch)
        if previous:
            if not self.rank:
                ck.remove(previous, read(previous / "complete.json"))
                (scratch / "latest.json").unlink()
            ck.barrier(self.world)
        folder = ck.save(
            scratch, model, opt, self.key, {"step": scratch_step, "probe": True}
        )
        saved_state = ck.optimizer_digests(opt)
        start = timing(self.device)
        expected = update(model, opt, data, self.plan, scratch_step, inspect=True)
        elapsed = timing(self.device) - start
        after = ck.replica(model, self.world)
        moments = ck.optimizer_digests(opt)
        opt.release()
        del opt
        self.opt = None
        gc.collect()
        torch.cuda.empty_cache()
        opt = self.opt = ShardedAdam(model.parts(), c, self.rank, self.world)
        progress = ck.restore(folder, model, opt, self.key)
        require(progress["step"] == scratch_step, "Unexpected checkpoint step")
        require(
            saved_state == ck.optimizer_digests(opt),
            "Restored master weights or moments differ",
        )
        self.say("All optimizer shards match before replay")
        actual = update(model, opt, data, self.plan, scratch_step, inspect=True)
        restored = ck.replica(model, self.world)
        resumed = ck.optimizer_digests(opt)
        changed = [
            (r, k) for r, t in enumerate(moments) for k in t if t[k] != resumed[r][k]
        ]
        self.say("Resume check", after == restored, "changed optimizer groups", changed)
        require(not changed and after == restored, "Inexact optimizer or weight replay")
        for name in ("loss", "action", "video", "semantic", "spatial", "grad", "retry"):
            require(
                math.isclose(actual[name], expected[name], abs_tol=1e-6, rel_tol=1e-3),
                f"Resume mismatch {name} {expected[name]} vs {actual[name]}",
            )
        replay = {
            "after": after,
            "restored": restored,
            "optimizer_shards": moments,
            "expected": expected,
            "actual": actual,
            "seconds": elapsed,
        }
        self.say(
            "Replayed sharded state", after == restored, elapsed, "s", actual["loss"]
        )
        ck.barrier(self.world)
        if not self.rank:
            ck.remove(folder, read(folder / "complete.json"))
            (scratch / "latest.json").unlink()
            scratch.rmdir()
        self.status.set(evaluating="固定同一批观测、动作和噪声，检查能否拟合")
        fixed = overfit(model, data, opt)
        checks = ck.gather(
            {"parity": parity, "policy": policy, "gradient": gradient}, self.world
        )
        result = {
            "key": self.key,
            "passed": True,
            "initialized": self.initial,
            "tests": tests,
            "checks": checks,
            "replay": replay,
            "fixed": fixed,
            "validation": val,
            "original": original,
            "initial": initial,
            "plan": self.plan.description(),
        }
        if not self.rank:
            write(PROOF, result)
        self.say("Preflight accepted", self.key)
        self.status.set(state="running", evaluating="检查通过，等待重新加载原始参数")
        ck.barrier(self.world)

    def persist(self):
        self.status.set(state="running", evaluating=f"保存第 {self.step} 步的分片断点")
        start = time.monotonic()
        ck.save(STATES, self.model, self.opt, self.key, {"step": self.step})
        self.say("Checkpoint saved", self.step, round(time.monotonic() - start, 2), "s")

    def export(self, name, extra):
        self.status.set(evaluating=f"导出第 {self.step} 步模型 {name}")
        if not self.rank:
            row = ck.export(self.model, self.key, self.step, name, extra)
            self.say("Export", name, self.step, row["sha"])
        ck.barrier(self.world)

    def monitor(self):
        path = RUN / f"validation/step-{self.step:07}.json"
        if path.is_file():
            report = read(path)
            require(
                report["key"] == self.key
                and report["replica"] == ck.replica(self.model, self.world),
                "Evaluation checkpoint mismatch",
            )
            self.status.set(validation=report["validation"])
            return
        last = self.step == self.plan.total
        stage = self.plan.phase(self.step - 1)
        validation = self.validate()
        tag = (
            "warm" if stage.name == "warm" else "final" if last else f"s{self.step:07}"
        )
        rolling = self.evaluate(tag, "rolling")
        common = self.evaluate(f"common-{self.step:07}", "common")
        bundle = {
            "key": self.key,
            "step": self.step,
            "validation": validation,
            "replica": ck.replica(self.model, self.world),
            "rolling": rolling,
            "common": common,
        }
        if stage.name == "joint":
            for name, trial, metric in (
                ("rolling", rolling, "action"),
                ("common", common, "common"),
            ):
                score = [trial["success"], -trial["losses"], -validation[metric]]
                index = RUN / f"models/best-{name}/model.json"
                take = [None]
                if not self.rank:
                    previous = read(index)["evaluation"] if index.is_file() else None
                    take[0] = (
                        not previous
                        or score > previous["score"]
                        or previous["step"] == self.step
                    )
                dist.broadcast_object_list(take, src=0)
                if take[0]:
                    self.export(
                        "best-" + name,
                        {
                            "step": self.step,
                            "score": score,
                            "trial": trial,
                            "validation": validation,
                        },
                    )
        if last:
            self.export("final", bundle)
        if not self.rank:
            write(path, bundle)
            self.status.append("validation", bundle)
        ck.barrier(self.world)

    def train(self, resume):
        descriptor = RUN / "run.json"
        proof = read(PROOF)
        if (
            self.initial != proof["initialized"]
            or self.plan.description() != proof["plan"]
        ):
            raise ValueError("Reinitialization or plan differs from verified version")
        if resume:
            if read(descriptor)["key"] != self.key:
                raise ValueError("Different inputs from the original job")
            folder = ck.latest(STATES)
            if folder is not None:
                info = ck.restore(folder, self.model, self.opt, self.key)
                self.step = info["step"]
                self.phase(self.model.phase)
            self.status.resume(self.step)
            if self.step in self.plan.eval:
                self.monitor()
        else:
            if not self.rank:
                write(
                    descriptor,
                    {
                        "key": self.key,
                        "identity": self.details,
                        "plan": self.plan.description(),
                        "ranks": self.data.sizes,
                        "parameters": count(self.model),
                        "start": time.time(),
                        "proof": digest(PROOF),
                    },
                )
            self.status.set(validation=dict(proof["validation"], step=0))
        ck.barrier(self.world)
        accumulated = 0.0
        n = 0
        while self.step < self.plan.total:
            stage = self.plan.phase(self.step)
            self.phase(stage.name)
            start = timing(self.device)
            row = update(
                self.model,
                self.opt,
                self.data,
                self.plan,
                self.step,
                inspect=self.step == stage.start,
            )
            accumulated += timing(self.device) - start
            n += 1
            self.step += 1
            if (
                self.step == stage.start + 1
                or not self.step % self.config["log_interval"]
                or (row["choice_loss"] is not None and stage.name != "warm")
                or self.step in self.plan.eval
                or self.step in self.plan.save
            ):
                memory = self.memory.report(50)
                self.status.log(stage, self.step, row, accumulated / n, memory)
                self.say(
                    f"{stage.name} {self.step}/{self.plan.total} loss={row['loss']:.6f} "
                    f"action={row['action']:.5f} video={row['video']} retry={row['retry']:.5f} "
                    f"norm={row['grad']:.4f} seconds={accumulated / n:.3f} "
                    f"VRAM>={min(r['used_pct'] for r in memory)}%"
                )
                accumulated = 0.0
                n = 0
            if self.step in self.plan.save:
                self.persist()
            if self.step in self.plan.eval:
                self.monitor()
        if not self.rank:
            write(
                RUN / "trained.json",
                {
                    "key": self.key,
                    "step": self.step,
                    "trained": time.time(),
                    "selected": {
                        k: read(RUN / f"models/best-{k}/model.json")["step"]
                        for k in ("common", "rolling")
                    },
                },
            )
        self.status.event("训练与定期评测结束，准备独立复测")
        ck.barrier(self.world)

    def test(self):
        trained = read(RUN / "trained.json")
        require(
            trained["key"] == self.key
            and trained["step"] == self.plan.total
            and self.initial == read(PROOF)["initialized"],
            "Incomplete or changed run",
        )
        self.status.resume(self.plan.total)
        self.phase("warm")
        self.status.set(phase="joint", memory=self.memory.report(50))
        scores = {}
        scores["release"] = self.evaluate("control", "release", panel="heldout", step=0)
        scores["initialized"] = self.evaluate(
            "heldout-initial", "rolling", panel="heldout", step=0
        )
        require(
            ck.replica(self.model, self.world) == self.initial,
            "Changed reference policy",
        )
        scores["guarded_release"] = self.evaluate(
            "heldout-prior", "guarded_release", panel="heldout", step=0
        )
        for name, variants in [
            ("common", [("common", "heldout-common"), ("guarded", "heldout-guarded")]),
            ("rolling", [("no_semantic", "heldout-ablation"), ("rolling", "heldout")]),
        ]:
            row = ck.load_export(self.model, "best-" + name)
            require(
                row["key"] == self.key and row["step"] == trained["selected"][name],
                "Mismatched selected weights",
            )
            require(
                ck.replica(self.model, self.world) == row["replica"],
                "Incorrect model export",
            )
            for mode, tag in variants:
                scores[mode] = self.evaluate(
                    tag, mode, panel="heldout", step=row["step"]
                )
        if not self.rank:
            write(RUN / "done.json", dict(**trained, scores=scores, done=time.time()))
        self.status.set(
            state="done",
            phase="done",
            step=self.plan.total,
            next_eval=None,
            eta=0,
            evaluating=None,
            error=None,
        )
        self.say("All evaluations complete", scores)


def local_parameters(opt):
    return {name: sum(b.width for b in blocks) for name, blocks in opt.active.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", "train", "resume", "test"])
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if rank != local or world != torch.cuda.device_count():
        raise ValueError("Use exactly one process per visible GPU on one node")
    torch.cuda.set_device(local)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda", local)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=45))
    status = Status(rank)
    try:
        job = Job(args.command, rank, world, device, status)
        if args.command == "verify":
            job.probe()
        elif args.command == "test":
            job.test()
        else:
            job.train(args.command == "resume")
        ck.barrier(world)
    except Exception as exc:
        if not rank:
            status.set(
                state="failed",
                evaluating=None,
                error=f"{type(exc).__name__} {str(exc)[:260]}",
            )
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
