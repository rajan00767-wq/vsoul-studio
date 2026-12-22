# Working-Tree Recovery Archive Report

**HEAD:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec`
**Branch:** `v13.3-production-stabilization`
**Stashes:** 0
**Archive location:** `C:\Users\rajan\vsoul_recovery_5f7d0ae` — outside the repository

No `git checkout`, `reset`, `clean`, `restore` or `stash` was used. No commit was made. The licensing remediation was not reverted. No unrelated user work was overwritten.

---

## Archive contents

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `tracked_changes.binary.patch` | 221,081 | `74ea40f9c9f86977211a9b5b21d792f6ad923aafa2b9319a69f04da1a3c781d5` |
| `untracked_files.zip` | 11,467,333 | `34d5676a4bc1329423a0c870667f236444cc9a3ec5064ee4db4b28de43208b2b` |
| `git_status_porcelain.txt` | 2,229 | `d89b73cb7c980c839f2a7828c035aee8c7ee4c7f58defb522742af3c4de46564` |
| `untracked_paths.txt` | 1,481 | `fa111a154aeafa3b5c322be20d6b0cbbf7fb9c4fd832f5b79f4c1496e05ec532` |
| `HEAD.txt` | 82 | `c164e47d28529372b16ca83188cb784c308d5c6473071fb85fa930753b50c05d` |
| `SHA256SUMS.txt` | 441 | (index of the above) |

The patch was produced with `git diff --binary HEAD --output=<path>` so git writes the bytes itself — an earlier attempt piping through PowerShell `Out-File` was discarded because it would have re-encoded binary hunks.

Per-file SHA-256 for all 20 modified tracked files is recorded in `RECOVERY_MANIFEST.json`, alongside each file's HEAD blob id.

---

## Restore verification — performed, passed

The archive was not merely written; it was proven to reconstruct the exact current state.

1. A pristine tree was extracted from `git archive HEAD` into a scratch directory and committed locally as a base.
2. `git apply --check tracked_changes.binary.patch` → **exit 0**.
3. `git apply tracked_changes.binary.patch` → **exit 0**.
4. Every restored file was SHA-256 compared against the live working tree:

```
VERIFIED_MATCH=20   MISMATCH=0   (of 20)
catvton deleted in restore = True
```

**All 20 modified tracked files restore byte-for-byte identical**, and the deletion of `pipelines/catvton_pipeline.py` is correctly reproduced as a deletion rather than an empty file.

5. The untracked archive was expanded to a scratch directory and compared file by file:

```
UNTRACKED_VERIFIED=40   BAD=0   (of 40)
```

> An initial zip was rejected during verification: `Compress-Archive` had flattened `pipelines/enhancement_face_review.py` and `pipelines/uniform_drape_pipeline.py` to the archive root, so they would not have restored to the right place. The archive was rebuilt from a path-preserving staging copy and re-verified clean. The hash in the table above is the corrected archive.

All scratch verification directories were removed afterwards. The project tree was never a target of any restore.

---

## Scope note on untracked paths

43 untracked entries exist. 40 files are archived. Three directories are deliberately excluded as regenerable build/tool artifacts, not user work:

| Excluded | Reason |
| :--- | :--- |
| `.venv_litert_v13_3_42/` | 224 MB isolated LiteRT virtualenv, reinstallable |
| `.pytest_cache/` | pytest scratch |
| `gfpgan/` | tool-generated weights cache |

They remain untouched on disk. The earlier figure of "33 untracked paths" in the task brief predates this session's own report files; the live count is 43 entries, and `untracked_paths.txt` records the full list.

---

## Post-archive state check

```
HEAD      = 5f7d0aedc2caab047b0eadcebddcb5e9f599eeec
modified  = 20
stashes   = 0
catvton   = still deleted
runtime_admission.json sha256 = 841868ef6673301a5c180c5932397abaf32fd47696eb63beac7761f8851c5122  (unchanged)
```

The working tree is in exactly the state it was found in. The licensing remediation is now recoverable from outside the repository.

---

## Recovery procedure, if ever needed

```bash
cd <fresh clone at 5f7d0ae>
git apply C:/Users/rajan/vsoul_recovery_5f7d0ae/tracked_changes.binary.patch
# then expand untracked_files.zip over the tree root
```

Verify first with `git apply --check`. Confirm `SHA256SUMS.txt` before trusting the archive.
