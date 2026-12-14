"""IK solvers and the IK operator node."""

# Default of IK_SOLVER_TYPE (ik_op.main); the dataflow renderer writes it into the generated env.
DEFAULT_SOLVER_TYPE = "dls"
# Every value IK_SOLVER_TYPE may take; the IK operator refuses any other.
SOLVER_TYPES = ("dls", "tracik", "de", "simple")
