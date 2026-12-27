"""Optional actuator interventions, downstream of the policy. Simulation only."""

FAULTS = ("none", "delay", "shallow", "slip")


class Actuator:
    def __init__(self, fault):
        if fault not in FAULTS:
            raise ValueError(fault)
        self.fault = fault
        self.pregrasp = None

    def apply(self, command, step, boundary, hand):
        # Use the initial approach command as a temporary lower travel limit.
        arm = command.reshape(2, -1)[hand]
        if step == 63:
            self.pregrasp = arm[:-1].copy()
        if self.fault == "shallow" and 64 <= step < boundary:
            arm[:-1] = self.pregrasp
        elif self.fault == "delay" and 74 <= step < boundary - 4:
            arm[-1] = 0.55
        elif self.fault == "slip" and boundary - 9 <= step < boundary - 2:
            arm[-1] = 0.55
        return command
