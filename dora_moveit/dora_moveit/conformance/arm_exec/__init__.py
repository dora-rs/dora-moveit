"""arm-exec/2 on a running arm: ``dora-moveit-check arm-exec`` (docs/CONFORMANCE.md, docs/ARM_EXEC.md).

``checks`` holds the step ids (in the Design order), their time limits and the pure helpers (the reply check against
the packaged schema, the config file, the motions); ``suite`` renders and runs the flow and drives ``arm_command``
over the wire as a gateway would.
"""
