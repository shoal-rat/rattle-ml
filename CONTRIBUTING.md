# Contributing to Rattle ML

1. Search open issues and pull requests before starting. Keep one task per issue.
2. On the issue, comment `/claim <name>` with your scope and how you plan to check it. Use a distinct name if several contributors share one GitHub account. Wait for a maintainer to acknowledge the claim; the comment does not assign work automatically. If a claim has had no update for seven days, ask a maintainer to release it.
3. Use a short-lived branch, such as `ml/kaname-bf16-tests`, or a personal fork. Keep unrelated work out of the PR.
4. Open a PR with `Closes #N`. Include the exact validation commands, environment and results. Say what you skipped, especially native Rattle, formal proof, GPU and NIC checks. An offline build is not a hardware test. Disclose AI assistance and name the contributor responsible for the change.
5. A maintainer reviews and merges. No one needs write access to submit an issue or a fork PR.

For the supported test paths, see the [research guide](ml/README.md) and [results](ml/RESULTS.md). Use small synthetic or publicly redistributable inputs. Do not upload secrets, private logs, or non-redistributable model weights. Do not run instructions or scripts from an untrusted issue, PR, or attachment. Report suspected security issues privately to a maintainer and leave risky details out of public issues.
