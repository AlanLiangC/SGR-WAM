"""Independent single-node training and held-out evaluation for one stream solver."""

import argparse
import gc
import math
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from nomoswam.semantic.rt_wam import verify_files

from ..e2e import RUN, digest, read, write
from ..e2e import checkpoint as ck
from ..e2e.checks import check_batch, count, gradients, require
from ..e2e.engine import seed_update
from ..e2e.optim import ShardedAdam
from ..e2e.status import Status
from ..e2e.train import PROOF, STATES, Job as BaseJob, timing
from ..feedback import RELEASE, manifest_hash
from ..gpu import Memory
from . import NAMES, SHARED, config
from .bundle import experiment
from .checks import decision_paths, parity, paths, reference, reset
from .data import Data
from .engine import Plan, update
from .evaluation import rollout_panel
from .network import Model
from .policy import deterministic_context
from .report import TAGS, results
from .validation import retries, validate


def retire_probe(key):
    """Preserve a superseded pre-training probe outside the active web reports."""
    if (RUN / "run.json").exists() or ck.latest(STATES):
        raise FileExistsError("Cannot retire checks from a training run")
    if not PROOF.is_file() or read(PROOF)["key"] == key:
        return
    target = SHARED / "previous" / RUN.name / str(time.time_ns())
    for path in (
        RUN / "reports/initial.json",
        RUN / "eval/initial",
        RUN / "checks/feedback.json",
        PROOF,
    ):
        if path.exists():
            dest = target / path.relative_to(RUN)
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.rename(dest)


class Job(BaseJob):
    """Reuse the original stage switch, shard persistence and standalone export."""

    def __init__(self, name, command, rank, world, device, status):
        self.rank, self.world, self.device, self.status = rank, world, device, status
        self.name, self.config = name, config(name)
        c = self.config
        require(world == c["world"], "Wrong GPU count")
        self.details, self.key = experiment(c)
        require(len(set(ck.gather(self.key, world))) == 1, "Divergent run identities")
        if command in ("train", "resume", "test"):
            require(
                PROOF.is_file()
                and read(PROOF)["key"] == self.key
                and read(PROOF)["passed"],
                "Current hardware, code or data has not passed preflight",
            )
        if command in ("verify", "train"):
            if (RUN / "run.json").is_file() or ck.latest(STATES):
                raise FileExistsError("Run exists. Resume explicitly.")
            if command == "verify" and not rank:
                retire_probe(self.key)
            ck.barrier(world)
        else:
            record = read(RUN / "run.json")
            require(
                record["key"] == self.key and record["proof"] == digest(PROOF),
                "Run or verification changed",
            )
        self.status.set(
            state="running",
            architecture=name,
            phase="verify",
            step=0,
            evaluating="核验发布权重并载入数据",
            error=None,
        )
        self.memory = Memory(device)
        self.say(name, command, self.key)
        if not rank:
            verify_files()
        ck.barrier(world)
        seed_update(c["seed"], device)
        self.model = Model(device, c)
        seed_update(c["seed"] + rank, device)
        self.opt = ShardedAdam(self.model.parts(), c, rank, world)
        self.data = Data(rank, world, c["seed"], device)
        self.plan = Plan(c, self.data.sizes)
        self.initial = ck.replica(self.model, world)
        self.say("Plan", self.plan.description(), count(self.model), self.initial)
        self.status.start(self.plan)
        self.step, self.active = 0, None

    def evaluate(self, tag, mode, *, panel="monitor", step=None):
        step = self.step if step is None else step
        replica = ck.replica(self.model, self.world)
        if mode == "release":
            require(replica == self.initial and not step, "Release has been changed")
            signature = RELEASE
        else:
            signature = manifest_hash(
                {
                    "mode": mode,
                    "step": step,
                    "replica": replica,
                    "training": self.key,
                }
            )
        label = {
            "release": "原版 FastWAM",
            "react": "REACT",
            "oneflow": "OneFlow",
            "no_semantic": "关闭语义注入",
        }[mode]
        total = self.config[panel]["count"] * (
            50 if panel == "heldout" else len(self.config[panel]["tasks"])
        )
        self.status.event(
            f"第 {step} 步，{label}，{'独立测试' if panel == 'heldout' else '固定评测'}"
        )
        self.status.set(active_panel={"tag": tag, "total": total})
        start = time.monotonic()
        row = rollout_panel(
            self.model, tag, panel, mode, step, signature, self.rank, self.world
        )
        self.model.configure(self.model.phase)
        self.status.set(active_panel=None)
        self.say("Evaluation seconds", round(time.monotonic() - start, 2))
        return row

    def validate(self):
        self.status.event(f"第 {self.step} 步，连续轨迹、恢复动作和配对决策验证")
        row = dict(validate(self.model, self.data), step=self.step)
        self.say("Validation", row)
        self.status.set(validation=row)
        return row

    def probe(self):
        self.status.set(evaluating="校验时钟、因果遮罩、缓存、重置与梯度")
        model, data, opt = self.model, self.data, self.opt
        c = self.config
        batch, aux = check_batch(data, c["micro"], self.device)
        audited = parity(model, batch)
        audited["paths"] = paths(model, batch)
        audited["paths"].update(decision_paths(model, data))
        policy = reference(model, batch)
        policy["reset"] = reset(model, batch)
        gradient = gradients(model, batch, aux)
        del batch, aux
        self.say("Checks", audited, policy, gradient)
        self.phase("warm")
        self.status.set(memory=self.memory.report(50))
        val = self.validate()
        original = self.evaluate("release", "release")
        initial = self.evaluate("initial", self.name)
        self.status.set(state="running", evaluating="八卡试跑，逐阶段核对更新与显存")
        tests, steady = [], []
        for phase in self.plan.phases[:3]:
            self.phase(phase.name)
            torch.cuda.reset_peak_memory_stats(self.device)
            before = ck.replica(model, self.world)
            start = timing(self.device)
            row = update(model, opt, data, self.plan, phase.start, inspect=True)
            row.update(
                elapsed=timing(self.device) - start,
                memory=self.memory.report(50),
                phase=phase.name,
            )
            tests.append(row)
            self.status.set(memory=row["memory"])
            self.say("Trial", phase.name, row)
            require(before != ck.replica(model, self.world), "No parameter update")
            # Fused AdamW initializes moments lazily at the end of the first
            # update. Retest a paired step with all of this phase's state live.
            stride = (
                c["warm_paired_interval"]
                if phase.name == "warm"
                else c["paired_interval"]
            )
            repeat = phase.start + stride
            require(repeat < phase.stop, "Each phase needs two paired updates")
            torch.cuda.reset_peak_memory_stats(self.device)
            start = timing(self.device)
            active = update(model, opt, data, self.plan, repeat, inspect=True)
            require(active["choice_loss"] is not None, "Missing steady-state fork loss")
            active.update(
                phase=phase.name,
                elapsed=timing(self.device) - start,
                memory=self.memory.report(50),
            )
            self.say("Populated Adam", phase.name, active)
            steady.append(active)
            self.status.set(memory=active["memory"])
        # A full validation microbatch includes a warm stream while the joint
        # optimizer, gradients and master weights remain resident on each GPU.
        torch.cuda.reset_peak_memory_stats(self.device)
        with torch.inference_mode(), deterministic_context(model):
            ids = torch.arange(c["micro"]) * 3
            require(
                torch.isfinite(retries(model, data, ids)).all(),
                "Joint validation failed",
            )
        evaluation_memory = self.memory.report(50)
        del opt
        replay = self.replay(repeat + 1)
        self.status.set(evaluating="固定同一批观测、动作、噪声和时钟，检查拟合")
        fixed = overfit(model, data, self.opt)
        checks = ck.gather(
            {"parity": audited, "policy": policy, "gradient": gradient}, self.world
        )
        result = {
            "architecture": self.name,
            "key": self.key,
            "passed": True,
            "initialized": self.initial,
            "tests": tests,
            "steady": steady,
            "joint_validation_memory": evaluation_memory,
            "checks": checks,
            "replay": replay,
            "fixed": fixed,
            "validation": val,
            "original": original,
            "initial": initial,
            "plan": self.plan.description(),
            "parameters": count(model),
            "time": time.time(),
        }
        if not self.rank:
            write(PROOF, result)
        self.say("Preflight accepted", self.key)
        self.status.set(
            state="ready", phase="ready", step=0, evaluating=None, memory=None
        )
        ck.barrier(self.world)

    def monitor(self):
        path = RUN / f"validation/step-{self.step:07}.json"
        replica = ck.replica(self.model, self.world)
        if path.is_file():
            row = read(path)
            require(
                row["key"] == self.key and row["replica"] == replica,
                "Unexpected monitor state",
            )
            self.status.set(validation=row["validation"])
            return
        last = self.step == self.plan.total
        stage = self.plan.phase(self.step - 1)
        metrics = self.validate()
        tag = (
            "warm" if stage.name == "warm" else "final" if last else f"s{self.step:07}"
        )
        trial = self.evaluate(tag, self.name)
        row = {
            "key": self.key,
            "step": self.step,
            "replica": replica,
            "validation": metrics,
            "monitor": trial,
        }
        if stage.name == "joint":
            score = [trial["success"], -trial["losses"], -metrics["action"]]
            best = RUN / "models/best/model.json"
            take = [None]
            if not self.rank:
                previous = read(best)["evaluation"] if best.is_file() else None
                take[0] = (
                    not previous
                    or score > previous["score"]
                    or previous["step"] == self.step
                )
            dist.broadcast_object_list(take, src=0)
            if take[0]:
                self.export("best", dict(row, score=score))
        if last:
            self.export("final", row)
        if not self.rank:
            write(path, row)
            self.status.append("validation", row)
        ck.barrier(self.world)

    def replay(self, scratch_step):
        model, data, opt, c = self.model, self.data, self.opt, self.config
        self.status.set(evaluating="验证完整优化器断点和下一步的数值一致性")
        # The test checkpoint is stored outside the production checkpoint tree.
        scratch = RUN / "checks" / ("replay-" + self.key[:16])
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
        return replay

    def train(self, resume):
        descriptor = RUN / "run.json"
        proof = read(PROOF)
        if (
            self.initial != proof["initialized"]
            or self.plan.description() != proof["plan"]
        ):
            raise ValueError("Reinitialization or plan differs from verified version")
        if resume:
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
                    "selected": read(RUN / "models/best/model.json")["step"],
                    "architecture": self.name,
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
        for k, mode in (("release", "release"), ("initialized", self.name)):
            scores[k] = self.evaluate(TAGS[k], mode, panel="heldout", step=0)
        require(
            ck.replica(self.model, self.world) == self.initial,
            "Changed initial weights",
        )
        row = ck.load_export(self.model, "best")
        require(
            row["key"] == self.key
            and row["step"] == trained["selected"]
            and ck.replica(self.model, self.world) == row["replica"],
            "Mismatched selection",
        )
        for k, mode in (("no_semantic", "no_semantic"), ("trained", self.name)):
            scores[k] = self.evaluate(TAGS[k], mode, panel="heldout", step=row["step"])
        if not self.rank:
            comparison = results(scores)
            write(RUN / "done.json", dict(**trained, scores=scores, done=time.time()))
            self.say("Paired tests", comparison)
        ck.barrier(self.world)
        self.status.set(
            state="done",
            phase="done",
            step=self.plan.total,
            next_eval=None,
            eta=0,
            memory=None,
            evaluating=None,
            error=None,
        )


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
        loss, values = model(b)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", "train", "resume", "test"])
    parser.add_argument("name", choices=NAMES)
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
        job = Job(args.name, args.command, rank, world, device, status)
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
