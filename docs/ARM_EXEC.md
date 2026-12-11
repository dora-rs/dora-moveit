# arm-exec/2: the gateway protocol of `arm_command`

> **Experimental / 实验性：** `arm-exec/2` (this protocol, its schema and its test vectors) is a working draft used by an early ARP (Agentic Robot Protocol) prototype. It may change without notice and is not a published ARP specification.
>
> `arm-exec/2`（本协议及其 schema 和测试向量）是 ARP（智能体机器人协议）早期原型所用的工作草案，可能随时变更，不是已发布的 ARP 规范。

`arm-exec/2` is a token-authenticated loopback UDP protocol. A robot gateway uses it to drive the `arm_command` app
of this repo as the only positive authority over one stop domain (the arm and its gripper): it dispatches motions
under leases and health, fences with `retire` and `revoke`, asks for stop evidence and re-arms. The interface is
declared as `arm_exec` in `dora_moveit/dora_moveit/contracts/versions.yaml`. Its definition is the schema and the
test vectors listed under "Files"; this document explains them. Where the two differ, the schema wins.

`arm-exec/2` sits beside the operator interface `arm_api` (`docs/ARM_API.md`, version 1.0, unchanged) and reuses its
motion path. It is for the gateway only: it has no `release` and no `estop` op.

## Encoding

- A datagram is one UTF-8 JSON document of at most 65507 bytes and nesting depth 64. Duplicate keys, non-finite
  numbers, integers beyond float range, malformed UTF-8 and unknown keys in typed objects are rejected.
- Every u64 (epochs, sequences, fence counters, `*_ns`, stop revisions, `seq`, `samples`, `max_gap_ns`) is a
  canonical decimal string: `0`, or a nonzero digit followed by digits, at most `18446744073709551615`.
- Two small counts are JSON integers (type `u32`): `plan.points` and `max_motions`.
- Identifiers (type `id`) are 1 to 128 characters of `[A-Za-z0-9_.:-]`.
- `SourceTime` is `{value_ns, clock_domain, uncertainty_ns}`. `clock_domain` is the host's `boot_id`, and
  `uncertainty_ns` is at most `value_ns`.
- **One clock.** Every time is nanoseconds of the `arm_command` host's `CLOCK_MONOTONIC`, the clock domain that
  `binding.boot_id` names: `issued_at_ns` and `valid_until_ns` of a `HealthPulse`, the dispatch lease's and a
  renewal's `valid_until_ns`, `motion.valid_until.value_ns`, the rearm deadlines `D_adapter`, `D_relay` and
  `D_provider`, `ack_at_ns`, `armed_at_ns`, and every `SourceTime` `value_ns` the backend reports. The gateway is on
  the same host (loopback) and reads the same clock; a wall-clock time is never a valid value. `budget_ns`,
  `window_ns`, `max_gap_ns` and the two TTLs are durations in ns.
- Floats have no exponent form in the vectors, so every implementation prints them the same.
- Canonical form: `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.

The schema vocabulary is the one of nav-exec/2:

- `fields` and `optional` (a typed object), `ref`, `one_of` (exactly one alternative matches), `enum` (JSON
  equality), `map` (with `max`);
- scalar `type`: `null`, `id`, `u64`, `text`, `json`, `number`, `sha256`, `bool`;
- `min` and `max`;
- `checks` `eq`, `lt` and `le` on dotted paths.

It adds exactly three items, which a gateway's validator must also implement:

- the scalar type `u32`;
- `{"list": <spec>, "min": n, "max": n}`;
- the check `["within", A, B, T]`: the maps A and B have the same key set, and every `|A[k] - B[k]| <= T`
  (`T` is a path to a number).

A check path must never reach an optional field: a check that does would fail on a value that omits it, so a
field a check reads is required (a `one_of` alternative that requires it is fine).

## Files

In `dora_moveit/dora_moveit/contracts/`, shipped as package data:

- `arm_exec_v2.schema.json` and `arm_exec_v2.schema.json.sha256`;
- `test_vectors/arm_exec_v2.json` and `test_vectors/arm_exec_v2.json.sha256`.

The `.sha256` files use the `sha256sum` format: `<hex>  <file name>\n`. A gateway copies both files byte-identical
and pins the SHA-256. A vector is `{name, kind, raw, valid, canonical?}`: `raw` is the datagram text, `kind` a
schema definition, and `canonical` (valid vectors only) the canonical form of the parsed `raw`.
`tools/arm_exec_vectors.py` writes the vectors and both SHA files from Python values; `--check` exits 1 when one is
out of date. `versions.yaml` `arm_exec` carries the version `2.0` and a fingerprint over the schema's field paths.

## Transport and configuration

`ARM_EXEC_CONFIG` names a strict JSON file with exactly these keys:

| Key | Type |
|---|---|
| `protocol` | `"arm-exec/2"` |
| `port` | int, 1..65535 |
| `token` | string, 1..8192 bytes |
| `robot_id` | id |
| `resources` | `["arm","gripper"]` or `["arm"]` |
| `simulated` | bool |
| `max_pending` | int, at least 3 |
| `max_motions` | int, 32..4294967295 (a u32) |
| `health_max_ttl_ns` | u64 string, at least 1 |
| `lease_max_ttl_ns` | u64 string, at least 1 |

No key has a default. In particular the two TTLs are safety values of the operator: no value exists in code.
The file holds the token: give it mode 0600, owned by the user that runs `arm_command`.

`arm_command` refuses to start, naming the key, when the file is malformed, when `ARM_API_APP_PORT` is not `off`,
when `port` equals the operator port, or when `resources` differs from `capabilities.resources`. The socket is bound
to `127.0.0.1:<port>` after MoveGroup connects. At most 32 datagrams are read per 50 ms tick. The token is compared
in constant time and is never logged or echoed.

Setting `ARM_EXEC_CONFIG` is managed mode: the gateway is the only motion source. The operator port answers
`move_*` and `gripper*` with `not_allowed` ("managed by arm-exec/2"); `status`, `capabilities`, `motion`, `stop`,
`estop` and `release` are unchanged, and `capabilities.commands` shows those verbs with `ports: []`. `arm_api`
stays 1.0.

## Envelope

- **Request:** exactly `{"v":"arm-exec/2","id","token","op","params"}`. `op` is one of `describe`, `health`,
  `dispatch`, `lookup`, `renew`, `cancel`, `retire`, `revoke`, `evidence`, `rearm`, `state`. The schema validates
  `params` per op (`ArmRequest`).
- **Reply:** `{"v":"arm-exec/2","id","ok","value","error"?}`. On success `ok` is true, `value` is the op's value and
  there is no `error`. On failure `ok` is false, `value` is null and `error` is an `ArmError`.
- **Generic error:** the reply to anything that fails before or at authentication, to an unknown op, or to params the
  op's decoder rejects is
  `{"v":"arm-exec/2","id":"invalid","ok":false,"value":null,"error":{"code":"BAD_REQUEST"}}`. It reflects no input,
  and a wrong token gets the same bytes as malformed JSON.
- **Unknown outcome:** when a driver call raises, no reply is sent. The outcome is unknown, and the gateway resolves
  it with `lookup`.

`describe` and `state` take `{}` (`EmptyParams`); `lookup` takes `{motion_id}`; `health` takes a `HealthPulse`
`{binding, simulated, sequence, issued_at_ns, valid_until_ns}` (nav-exec/2's, with `sequence` at least 1 and
`issued_at_ns` below `valid_until_ns`); `cancel` takes `CancelParams` `{binding, control_epoch, task_id,
motion_id}`; `retire` a `RetireRequest`; `revoke` a `RevokeRequest`; `rearm` a `RearmParams`. `dispatch`, `renew`
and `evidence` are described below.

## Binding and scope

`Binding` is `{robot_id, boot_id, backend_instance, resources}`. `backend_instance` is `arm_api`'s `instance_id`;
`boot_id` is the arm_command host's boot id; `resources` is `["arm"]` or `["arm","gripper"]` (arm before gripper).

Every op except `describe`, `lookup` and `state` carries a `binding`, and every one of them except `health` and
`rearm` also a `control_epoch`. They are checked first:

- a binding that is not equal, or a `simulated` that differs from the config, is `BACKEND_IDENTITY`;
- an epoch that is not equal is also `BACKEND_IDENTITY`. Exception: `revoke` accepts any epoch not above the current
  one, because a stop is always honoured. `rearm` carries `expected_epoch` in its attempt instead.

## Authority state

One stop domain (arm and gripper). State: `control_epoch` (starts `"1"`), `latched` (true), `needs_revoke` (true),
`fence_seq` (0, plus 1 per revoke or retire), `stop_revision` (the latest revoke's), `health_until` (none), per
motion a `lease_seq` and `lease_until`, and the operation records (`operation_id` to result, `attempt_id` to
result). A fresh `arm_command` can therefore do nothing positive until the gateway has run revoke, then evidence,
then rearm.

Each fence and stop gets its own adapter stop id, which the gate forwards unchanged: `arm-exec:f<fence_seq>:<inst8>`
(fence), `arm-exec:c<n>:<inst8>` (cancel), `:l<n>:` (lease), `:h<n>:` (health), `:d<n>:` (hard deadline); `<inst8>` is
the first 8 characters of `backend_instance`. Every stop stops the arm and the gripper.

| Event | Rule |
|---|---|
| `revoke` (new `operation_id`) | `stop_revision` at least the last one, else `FENCE_SUPERSEDED`. `fence_seq` +1, fence stop, every ACTIVE motion `CANCELED` `revoked`, `latched`, `needs_revoke` false (this revoke is the fresh fence a rearm needs), leases dropped. Value: `FenceAck` (`ack_at_ns`: the clock read immediately before the stop is sent; a stop id is unique, so its confirmation cannot precede it) |
| `retire` (new `operation_id`) | The motion must be known and of `task_id`, else `NOT_FOUND`. A motion finalized by a revoke, or any retire while latched: `FENCE_SUPERSEDED` naming that revoke (the latest revoke once that one is no longer recorded). `fence_seq` +1. There is a fence stop in two cases. The motion is ACTIVE: it ends `CANCELED` `retired`, and the sibling's ACTIVE motion ends `CANCELED` `domain_stop`. Or (the settle stop) the motion has ended after it executed (`executed` true: `SUCCEEDED`, `ABORTED` or `CANCELED`) and no motion in the stop domain is ACTIVE: the record stays as it is (a `SUCCEEDED` keeps its `measured`). Otherwise (plan only or never executed, or another motion of the domain ACTIVE) no stop and the record stays final. Not latched afterwards. Value: `FenceAck` with a retire receipt |
| same `operation_id` again | Identical params: the original `FenceAck`, unchanged. Different params: `REFUSED` `OPERATION_CONFLICT` |
| `cancel` | The motion must be ACTIVE (unknown: `NOT_FOUND`; final: `NOT_ACTIVE`). Cancel stop; every ACTIVE motion `CANCELED` `user`. No fence. Value: the record |
| a stop that raises and is not sent again (a retire's fence stop, the cancel stop, the stop after a `dispatch` whose driver call raised) | No reply (the outcome is unknown); the motions stay ACTIVE; `latched`, `needs_revoke`. Lease, deadline and health stops are not in this row: they are sent again on the next tick |
| `health` | Binding and `simulated` match. `sequence` above the last (equal with identical content: `{}` again; lower: `REFUSED` `HEALTH`). `issued_at_ns` at most now, now below `valid_until_ns`, and `valid_until_ns` minus now at most `health_max_ttl_ns`, else `REFUSED` `HEALTH`. Sets `health_until`. It never clears a latch. Value `{}` |
| health lapses (tick, armed, now at least `health_until`) | Health stop; ACTIVE motions `CANCELED` `health_expired`; `latched`, `needs_revoke` |
| lease lapses (tick, now at least a motion's `lease_until`) | Lease stop; that motion `ABORTED` `lease_expired`; the sibling's ACTIVE motion `CANCELED` `domain_stop`. Not latched |
| hard deadline passes (tick, now at least a motion's `hard_deadline_ns`) | Deadline stop; that motion `ABORTED` `deadline`; the sibling's ACTIVE motion `CANCELED` `domain_stop`. Not latched. `renew` never moves it; when a lease and the deadline have both passed, the earlier one decides (a tie is the deadline) |
| gate observed latched (operator estop, latching fault) | `latched`, `needs_revoke`; ACTIVE motions as `arm_api` settles them (`CANCELED` `estop`) |
| `rearm` | See below |

`max_pending` is the number of kept operation records, at least 3. The oldest record is evicted first, whatever its
kind; the latest revoke, the latest rearm attempt and the record just added never are. A new retire that would need
one of those to go is `REFUSED` `CAPACITY`. A revoke is never refused for capacity. (Evicting retires before older
revokes and attempts lost every new retire once those filled the records: a gateway replays the retire of the motion
it is settling after that motion's revoke.) Besides the latest revoke and the latest rearm attempt, the newest records
are kept, so a gateway that replays, after a revoke, the last N retires it sent before it needs `max_pending` of at
least N + 2.

## Dispatch, lookup and renew

`dispatch` params: `{binding, control_epoch, task_id, motion_id, resource, motion, lease: {sequence: "1",
valid_until_ns}}` (`DispatchParams`; `valid_until_ns` is at least 1). There is no dispatch-level `plan_only`: the
record's `plan_only` is `motion.plan_only`.

`motion` is the gateway SDK's `Motion` (robot-exec/2), verbatim, tagged by `kind`. It has five variants and never
`move_to`. Every variant carries `plan_only` (bool) and `budget_ns` (u64), and may carry `valid_until` (the
SDK's `SourceTime` `{value_ns, uncertainty_ns, clock_domain}`, or null); no other keys:

| `kind` | Required fields | Optional fields (also nullable) |
|---|---|---|
| `arm_named` | `name` | `valid_until` |
| `arm_joints` | `positions` (map joint to rad) | `valid_until` |
| `arm_pose` | `position` (3 numbers), `frame` | `orientation` (4 numbers, `[x, y, z, w]`, or null), `valid_until` |
| `arm_relative` | `dx`, `dy`, `dz`, `frame` | `valid_until` |
| `gripper` | `position` | `effort` (number or null), `valid_until` |

The schema bounds none of `position`, `effort` and `frame` further, so a value the schema accepts is never
`BAD_REQUEST`: a gripper `position` or `effort` outside [0, 1], and a `frame` that is not in `capabilities.frames`
(`base`), are `REFUSED` `bad_params` at run time.

**Hard deadline.** `valid_until` is the gateway's `SourceTime`, which has no `uncertainty_ns <= value_ns` rule; its
`clock_domain` is compared with `binding.boot_id` at run time, and the deadline uses `value_ns` only. The backend keeps the lease deadman and also enforces
`hard_deadline_ns = min(dispatch now_ns + budget_ns, valid_until.value_ns if valid_until is set, else no limit)`.
At `now >= hard_deadline_ns` an ACTIVE motion gets a deadline stop (stop id `arm-exec:d<n>:<inst8>`) and ends
`ABORTED` `deadline`; the sibling's ACTIVE motion ends `CANCELED` `domain_stop`. Nothing is latched (as for a lease
lapse). `renew` never moves the deadline, and a lease beyond it is accepted (the earlier one fires).


`dispatch` checks run in this order:

1. Scope (`BACKEND_IDENTITY`).
2. The `motion_id` replay: a known `motion_id` with identical params returns the existing record (idempotent, also
   after the motion ended); with different params it is `REFUSED` `DUPLICATE_MOTION_ID`. A retry is a lookup, so
   this runs before the latch, health, lease and deadline checks.
3. `latched`: `REFUSED` `LATCHED`.
4. No current health: `REFUSED` `HEALTH`.
5. Lease: now below `valid_until_ns` and at most now plus `lease_max_ttl_ns`, else `REFUSED` `LEASE`. A lease
   `sequence` other than `"1"` never gets here: the schema refuses it (`BAD_REQUEST`).
6. Clock domain: `valid_until.clock_domain` that differs from `binding.boot_id` is `REFUSED` `bad_params` (the
   schema takes any string there, so a foreign domain reaches this check).
7. Deadline: `hard_deadline_ns <= now` (a `valid_until` in the past, or `budget_ns` `"0"`) is `REFUSED` `DEADLINE`.
8. Resource and kind: a kind that does not fit `resource` is `REFUSED` `bad_params`; a gripper command without a
   declared gripper is `REFUSED` `no_end_effector`.
9. `motion_id` must also fit `arm_api`'s `[A-Za-z0-9_-]{1,64}`, else `REFUSED` `bad_params`.
10. Stamps: when not `plan_only`, for an arm and a gripper motion alike, both streams (`arm_joint_state` and
    `arm_status`) must be stamped by the same current `source_instance` of this boot, else `BACKEND_UNCONFIRMED`
    `UNSTAMPED` (or `NEW_INSTANCE`, `BOOT_MISMATCH`); after `restart_required` it is `NEW_INSTANCE`. A stream whose
    newest message is older than 2.0 s (the bound `describe.ready` uses) is `UNSTAMPED` too, so a dispatch is
    accepted only while `ready` could be true. Nothing moves on an adapter that does not stamp.
11. The `arm_api` path in its own order, with its results mapped: `gate_unknown` to `GATE_UNKNOWN`,
    `estop_active` to `ESTOP_ACTIVE`, `busy` to `BUSY` (also while a record of that resource is ACTIVE, see
    arrival below), `refused` *reason* to `REFUSED` *reason* (`unknown_name`, `limits`, `step_too_long`,
    `bad_params`, `no_end_effector`, `multi_chain`).

A `plan_only` gripper command (requirements R2.4 and R2.5) runs steps 1 to 9, the gate checks of step 11 (`GATE_UNKNOWN`, `ESTOP_ACTIVE`, `BUSY`)
and `arm_api`'s parameter checks (a `position` or `effort` outside [0, 1] is `bad_params`). It sends nothing to the
driver and is recorded `SUCCEEDED` at once with `executed: false` and no `measured`. The value of `dispatch` is the
record.

### Record

The value of `lookup {motion_id}` (`MotionRecord`); `NOT_FOUND` when unknown, including after an `arm_command`
restart. Fields on every record: `motion_id`, `task_id`, `resource` (`arm` or `gripper`), `control_epoch` (the epoch
at dispatch), `backend_instance`, `phase` (`ACTIVE`, `SUCCEEDED`, `ABORTED`, `CANCELED`), `reason` (text),
`plan_only`, `executed`. The schema is a `one_of`:

| Variant | phase / executed | Additional fields |
|---|---|---|
| arm, executed success | `SUCCEEDED` / true, `plan_only` false | `plan`, `measured`; check `["within", "measured.positions", "plan.final_joints", "measured.tolerance_rad"]` |
| arm, success without motion | `SUCCEEDED` / false (plan only, or already there) | `plan`; no `measured` |
| arm, other | `ACTIVE`, `ABORTED`, `CANCELED` | optional `plan` |
| gripper, executed success | `SUCCEEDED` / true, `plan_only` false | `measured` (`GripperMeasured`) |
| gripper, plan-only success | `SUCCEEDED` / false, `plan_only` true | no `measured` |
| gripper, other | `ACTIVE`, `ABORTED`, `CANCELED` | none |

Every `SUCCEEDED` record carries its result: `plan` for the arm, `measured` when executed.

- `Plan` is `{duration_s, points (u32), max_joint_change_rad, final_joints}`; `final_joints` maps the commandable
  chain's joint names to radians.
- `Measured` (arm) is `{source_id, seq, sampled_at, positions, tolerance_rad}`.
- `GripperMeasured` is `{outcome, position, source_id, seq, sampled_at}`: `outcome` is `reached` or `blocked`;
  `position` is the measured opening (0 closed, 1 open) as the adapter reported it. A measurement is reported, not
  judged, so the schema does not bound it (an adapter may report 1.0000001); the command's `position` is still
  refused outside [0, 1].
- `source_id` is the port name: `arm_joint_state` for the arm, `arm_status` for the gripper.

**Arrival.** When `arm_api` ends an executed arm motion `SUCCEEDED`, the record stays ACTIVE until a joint sample
proves arrival: from the current `source_instance`, stamped at or after the dispatch, within `tolerance_rad` of
`plan.final_joints` on every joint. That sample becomes `measured`. If none arrives within 0.5 s the record ends
`ABORTED` `arrival_unconfirmed`. `tolerance_rad` is the arrival tolerance of the flow's executor (default 0.02), the
same value `capabilities.tolerances.arrival_tolerance` reports. An executed gripper motion works the same way: the
first stamped `arm_status` whose `end_effector.id` is the command's id and whose `state` is the result becomes
`measured`; none within 0.5 s ends `ABORTED` `arrival_unconfirmed`.

**Finality.** After `cancel`, `retire` or `revoke` a record never changes; late plan or controller answers are
dropped. At least `max_motions` records are kept. A `dispatch` whose driver call raised gets no reply but is
recorded `ABORTED` `failed` (see gateway note 6).

Reasons. `ABORTED`: `plan_failed`, `ik_*`, `joint_jump`, `workspace`, `execution_failed`, `timeout`,
`lease_expired`, `deadline`, `arrival_unconfirmed`, `failed`, `refused:<why>`. `CANCELED`: `user`, `estop`, `revoked`,
`retired`, `domain_stop`, `health_expired`.

### Renew

`renew` params: `{binding, control_epoch, task_id, motion_id, sequence, valid_until_ns}`. The motion must be ACTIVE
(unknown, or not of the task: `NOT_FOUND`; ended: `NOT_ACTIVE`). `sequence` must be the last plus 1; an equal
sequence with identical content answers `{}` again; anything else is `REFUSED` `LEASE`. Also now below
`valid_until_ns` and at most now plus `lease_max_ttl_ns`. The value is `{}`.

## Evidence

`evidence` params: `{binding, control_epoch, after_fence_seq, window_ns}`. The request is checked first:
`after_fence_seq` must name a fence of this instance (else `NOT_FOUND`); a later revoke means `FENCE_SUPERSEDED`;
`window_ns` must be at least 1 and at most the kept history of 30 s, else `REFUSED` `bad_params`.

The roles are built from the sample store:

- **system:** the stop `arm_command` issued for that fence. A retire that sent no stop has none (with the settle stop only
  the retire of a motion that never executed, or of an ended motion while another motion of the domain was ACTIVE):
  `BACKEND_UNCONFIRMED` `NO_FENCE_STOP` (the gateway revokes when it needs a proof). The last report of the stop
  in a stamped `arm_status` that continues the stream decides (a repeated or backwards `seq` or stamp, a gap and
  another instance never replace it): `issued` is `STOP_PENDING`; `failed` is `BACKEND_UNCONFIRMED` `STOP_FAILED`;
  `confirmed` with `stop.stamp_mono_ns` below the fence's `ack_at_ns` is `BACKEND_UNCONFIRMED`
  `STOP_BEFORE_FENCE`; an ACTIVE motion in the domain is `BACKEND_UNCONFIRMED` `MOTION_ACTIVE`. Reports older than
  the kept history (30 s) are dropped, except the latest revoke's: its confirmation stays the proof for evidence
  and `rearm` until a newer revoke (every event that could void it latches with `needs_revoke` or sets
  `restart_required`).
- **joint_motion:** the window uses joint samples of the system role's `source_instance`, stamped at or after the
  confirmation (and the ack), ending at the newest sample. `seq` must be contiguous with at least 2 samples, and the
  window must span at least `window_ns`; shorter is `STOP_PENDING` while the stream is clean. A gap, a new
  instance, another boot or unstamped samples inside the window are `BACKEND_UNCONFIRMED` (`SEQ_GAP`,
  `NEW_INSTANCE`, `BOOT_MISMATCH`, `UNSTAMPED`): never a partial positive.
  - **A message dropped in transport is a gap too.** dora 1.1 can drop one on its direct zenoh path under
    congestion. Then revoke again for a new confirmation and a new window.
  - **No backpressure.** `arm_command`'s inputs `arm_joint_state` and `arm_status` have `queue_size: 100` and
    deliberately no `queue_policy: backpressure`. With it, an `arm_command` that stopped draining would hold the
    adapter's `send_output`, up to 60 s in dora-daemon 1.1. A node above the adapter must never stall the arm's
    control loop.
- **gripper** (only when `resources` has it): the newest stamped `arm_status` at or after the confirmation.
  `end_effector.state` `idle`, `reached` or `blocked`, or `failed` with fault `stopped` or `estop`, is positive;
  `moving` is `STOP_PENDING`; another fault is `BACKEND_UNCONFIRMED` `GRIPPER_FAULT`; no `end_effector` is
  `NO_GRIPPER_STATE`.

Shapes:

- `SystemRole`: `{source_id: "arm_status", source_instance, seq, sampled_at, stop_id, stop_state: "confirmed",
  stop_changed_at}`.
- `JointRole`: `{source_id: "arm_joint_state", source_instance, first_seq, last_seq, samples, window_start,
  window_end, max_gap_ns, joint_position_range_rad}`; `samples` is at least 2; checks `first_seq <= last_seq` and
  `window_start.value_ns <= window_end.value_ns`. The joint window uses only samples inside the kept history.
- `GripperRole`: `{source_id: "arm_status", source_instance, seq, sampled_at, state, fault}`; `fault` is text or
  null and the key is required.

The value is `StopEnvelope`: `{binding, simulated, control_epoch, fence: FenceAck, roles: {system, joint_motion,
gripper?}}` with the checks `fence.ack_at_ns <= roles.system.stop_changed_at.value_ns`,
`roles.system.stop_changed_at.value_ns <= roles.joint_motion.window_start.value_ns`, equal `source_instance` of
system and joint_motion, and `binding.boot_id` equal to `roles.joint_motion.window_start.clock_domain`. The
thresholds (stillness, window, maximum gap) are judged by the gateway, never by `arm-exec/2`.

## Fences, receipts and rearm

- `FenceRequest` is a `one_of`. Revoke: `{binding, simulated, operation_id, control_epoch, kind: "revoke",
  stop_revision}`. Retire: `{binding, simulated, operation_id, control_epoch, kind: "retire", task_id, motion_id}`.
- `FenceAck` is a `one_of`. Revoke: `{request, receipt: {robot_id, backend_instance, control_epoch, resources,
  revoked: true}, fence_seq, applied_fence_seq, ack_at_ns}`. Retire: the same with `receipt: {robot_id,
  backend_instance, control_epoch, resource, task_id, motion_id, retired: true}`. Checks: `fence_seq` equals
  `applied_fence_seq`; the receipt's `robot_id`, `backend_instance` and `control_epoch` equal the request's (for
  retire also `task_id` and `motion_id`). A revoke receipt can never stand in for a retire receipt.
- `FenceSuperseded` is `{binding, simulated, requested_operation_id, current_operation_id, current_fence_seq,
  ack_pending: false}`, carried in `error.superseded`.
- `rearm` params are `{attempt, fence}`. `RearmAttempt` is `{binding, simulated, attempt_id, expected_epoch,
  new_epoch, stop_revision, reason, D_adapter, D_relay, D_provider}` with `expected_epoch < new_epoch`,
  `D_adapter < D_relay < D_provider`.

`rearm` checks run in this order:

1. scope;
2. an `attempt_id` replay (identical: the recorded result; different: `OPERATION_CONFLICT`);
3. the gate (`GATE_UNKNOWN`, `ESTOP_ACTIVE`: the operator's `release` comes first);
4. not latched: `REFUSED` `NOT_LATCHED`;
5. `expected_epoch` differs from the current: `BACKEND_IDENTITY`;
6. `needs_revoke`: `REFUSED` `REVOKE_REQUIRED`;
7. `fence` not byte-equal to the latest revoke's `FenceAck`: `FENCE_SUPERSEDED`;
8. `stop_revision` differs from that revoke's: `FENCE_SUPERSEDED`;
9. now at least `D_adapter`: `REFUSED` `DEADLINE`;
10. no current health: `REFUSED` `HEALTH`;
11. that fence's system role not positive: `STOP_PENDING` or `BACKEND_UNCONFIRMED`.

On success `control_epoch` is `new_epoch`, `latched` is false and the value is `RearmResult`
`{attempt_id, control_epoch, armed_at_ns}`. The answer is final at once: there is one hop, and "prepare, then
final" collapses to the reply.

## `describe` and `state`

- `describe` value (`Describe`): `{protocol, binding, simulated, ready, restart_required, control_epoch, latched,
  capabilities, api_capabilities, max_motions}`. `capabilities` is exactly `["arm.motion/2", "arm.lease/2",
  "arm.fence/2", "arm.stop_evidence/2"]`, plus `"gripper.motion/2"` with a gripper. `api_capabilities` is the
  `arm_api` capabilities object. `ready` means the gate is fresh, a clean stamped joint stream (and status stream)
  from this boot is fresh, and `restart_required` is false. `restart_required` turns true when the adapter's
  `source_instance` changes after it was first seen, or its boot differs; it stays true for the life of the
  process, and positive ops then answer `BACKEND_UNCONFIRMED` `NEW_INSTANCE`.
- `state` value (`StateValue`): `{binding, control_epoch, latched, joints: {names, positions, sample}, tool_pose,
  gripper, gate, motions}`. `joints.names` are the description's joint names: text, not limited to the `id`
  pattern (the joint-name keys of `positions`, `final_joints` and `joint_position_range_rad` are free text too).
  `motions` are the ACTIVE records; `gate` is the `arm_api` status `gate` object (JSON).
  Each stamped part carries `sample`, `{source_id, source_instance, seq, sampled_at}` or null:
  - `joints.sample` is a `JointSample` (`source_id` is `arm_joint_state`).
  - `tool_pose` is `{position, orientation, frame, age_s, sample}` as in the `arm_api` status: `position` (3
    numbers, m) and `orientation` (4 numbers, `[x, y, z, w]`) are null before the first joint sample, `frame` is
    `base`, and `sample` is the joint sample it was computed from (`JointSample`).
  - `gripper` is null, or `{kind, position, target, id, state, fault, age_s, sample}`. The values are `arm_api`'s
    view, as in the `arm_api` status: the safety gate's echo of the adapter's report. `kind` is `gripper`;
    `position` and `target` (or null) are numbers as reported, nominally 0 to 1 and not bounded by the schema; `id`
    is text or null; `state` is one of `idle`, `moving`, `reached`, `blocked`, `failed`; `fault` is text or null.
    `sample` is the newest stamped `arm_status` (`StatusSample`, `source_id` `arm_status`), or null; it is not
    necessarily the message those values came from.
  - `age_s` is `arm_api`'s: seconds since the app last received that part by its own receive clock (a duration,
    never a wall-clock time), or null. `sample` is added to it, not a replacement.

## Errors

`ArmError` is a `one_of`:

- `{code: "FENCE_SUPERSEDED", superseded}`;
- `{code: "REFUSED", detail}`;
- `{code: "BACKEND_UNCONFIRMED", detail}`;
- `{code, detail?}` for `BAD_REQUEST`, `STOP_PENDING`, `BACKEND_IDENTITY`, `GATE_UNKNOWN`, `ESTOP_ACTIVE`, `BUSY`,
  `NOT_ACTIVE` and `NOT_FOUND` (`detail` is free text).

`REFUSED` details: `arm_api`'s `unknown_name`, `limits`, `step_too_long`, `bad_params`, `no_end_effector`,
`multi_chain`; `DUPLICATE_MOTION_ID`; and `LATCHED`, `NOT_LATCHED`, `HEALTH`, `LEASE`, `DEADLINE`,
`REVOKE_REQUIRED`, `OPERATION_CONFLICT`, `CAPACITY`.

`BACKEND_UNCONFIRMED` details: `UNSTAMPED`, `SEQ_GAP`, `NEW_INSTANCE`, `BOOT_MISMATCH`, `STAMP_BACKWARDS`,
`NO_FENCE_STOP`, `STOP_FAILED`, `STOP_BEFORE_FENCE`, `MOTION_ACTIVE`, `GRIPPER_FAULT`, `NO_GRIPPER_STATE`, `JOINTS_MISSING`
(a joint-window sample lacks a joint of the commandable chain, so the window proves nothing about it).

## Gateway notes

What a gateway (or the SDK) must know beyond the schemas:

1. A refused `rearm` attempt's result is final and is replayed for the same `attempt_id`: retry with a new
   `attempt_id`.
2. The gate latch is level-checked: a `revoke` taken while the operator's estop is held still stops and is
   acknowledged, but it is voided (`needs_revoke` stays set). Revoke again after the operator's `release`.
3. Scope is checked before replays: a `retire` retried after a `rearm` (a new `control_epoch`) answers
   `BACKEND_IDENTITY`, not its first `FenceAck`.
4. The adapter must run on the `arm_command` host (the same boot): its stamps are read on that host's
   `CLOCK_MONOTONIC`. An adapter on another host stamps another `boot_id`: that is `BOOT_MISMATCH`,
   `restart_required` turns true and stays true, and the domain never arms. After `restart_required` (a new adapter
   instance, or another boot), `dispatch` (not plan only), `renew`, `evidence` and `rearm` answer
   `BACKEND_UNCONFIRMED` `NEW_INSTANCE`, and no arrival is confirmed any more: an executed motion that was
   confirming ends `ABORTED` `arrival_unconfirmed`. Restart `arm_command`.
5. A motion's `frame` (`arm_pose`, `arm_relative`) is checked with resource and kind (step 8).
6. A `dispatch` whose driver call failed gets no reply (its outcome is unknown) and a stop `arm-exec:c<n>:<inst8>`;
   the sibling's ACTIVE motion ends `CANCELED` `domain_stop`. The motion is recorded `ABORTED` `failed` with its
   params (`executed` true unless it was plan only: the call may have sent it). `lookup` answers that record, and a
   retry of the same `dispatch` is the replay of step 2: it returns the record and never applies the motion again
   (an `arm_relative` step above all). Dispatch a new `motion_id` to try again. If that stop raises too (as a
   `cancel` stop that raises), the domain latches and needs a revoke: a new dispatch answers `REFUSED` `LATCHED`
   until revoke, evidence and rearm.
7. An ACTIVE record's `reason` is `planning`, `executing` or `confirming` (an executed motion that `arm_api` ended,
   waiting for its arrival proof).
8. Settle stop. To prove the arm still after an executed motion ended, `retire` it once no motion of the
   stop domain is ACTIVE: the retire's fence stop is sent, and `evidence` after that fence turns positive
   (`STOP_PENDING` until the adapter confirms the stop and the joint window fills), with no revoke, latch, rearm or
   new `control_epoch`. Until that evidence is in, settle one motion of a stop domain at a time and dispatch nothing
   to the domain:
   - while the stop is `issued` the gate drops (never queues) setpoints, trajectories and gripper commands and halts
     the executor, so an arm motion dispatched meanwhile ends `ABORTED` `execution_failed` and a gripper motion
     `ABORTED` `refused:stop_pending` (both `executed` true: each then needs its own settle);
   - an ACTIVE motion in the domain makes that evidence `BACKEND_UNCONFIRMED` `MOTION_ACTIVE`.

   The settle fence is an ordinary fence record and its stop report is not pinned: a fence that later retires
   evicted (`max_pending`) answers `NOT_FOUND`; a report older than the kept 30 s history is gone and the evidence
   stays `STOP_PENDING`; and the adapter holds one stop at a time, so a newer fence stop sent before it confirmed
   this one can leave this one `issued` (`STOP_PENDING`). In each of these cases, and whenever the evidence is not
   positive within the gateway's own bound, revoke. The settle stop changes behaviour, not the wire (`arm_exec`
   stays 2.0; `describe.protocol` and the capabilities are unchanged), so a gateway cannot tell an `arm_command`
   with it from an earlier one: it still handles `NO_FENCE_STOP` by revoking, which an earlier `arm_command` answers
   after every success and this one only in the cases of the retire row.
