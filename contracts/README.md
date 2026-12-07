# Interface versions

The two data files, `versions.yaml` and `port_types.yaml`, live in [`dora_moveit/dora_moveit/contracts/`](../dora_moveit/dora_moveit/contracts/)
so that they ship inside the installed package. This directory keeps the rules and the change history.

Every interface between dora-moveit's core and what plugs into it has a version, declared once in
[`versions.yaml`](../dora_moveit/dora_moveit/contracts/versions.yaml). Each interface is owned by dora-moveit.

## Version rules

- Versions are `MAJOR.MINOR`.
- **Minor +1:** an optional field, an enum value, an optional output.
- **Major +1:** a field removed or renamed, an optional field made required, a meaning or a unit changed.
- Only the current major is supported.

## Ranges in a package manifest

A package's `dora_moveit_package.yaml` lists, under `requires`, the range of each interface it works with:

```yaml
requires:
  arm_description: ">=1.0,<2"
```

A range is a comma-separated list of clauses `<op>MAJOR[.MINOR]` with `<op>` one of `>=`, `>`, `<=`, `<`, `==`;
`<2` means `<2.0`. The core checks `requires` **before it reads any other file of the package**: a package that
needs a newer interface gets a version error naming both versions, not a parse error about a field it does not
know. A malformed range is an error, never a pass. Accepted combinations go under `verified` in the manifest:
records only, never used for the check.

## Fingerprints

An interface whose fields are listed in code has a `fingerprint`: 16 hex digits over the sorted field names.
A test compares it with the code. When the fields change, bump the version, add an entry to
[`CHANGELOG.md`](CHANGELOG.md), then update the fingerprint.

## Where the table is read from

`dora_moveit.description.versions` reads `versions.yaml` and `port_types.yaml` from the `contracts` directory
inside the installed package, or from the directory named by `DORA_MOVEIT_CONTRACTS`; a directory named there
that has no `versions.yaml` is an error, never a silent fallback.

## Published schema files

`arm_exec` is defined by a schema and test vectors under `dora_moveit/contracts/` instead of a field table in code.
Each file has a `.sha256` next to it (`sha256sum` format: `<hex>  <file name>`), which a consumer pins when it copies
the file byte-identical. `python tools/arm_exec_vectors.py` writes the vectors and both SHA files;
`--check` exits 1 when one is out of date.
