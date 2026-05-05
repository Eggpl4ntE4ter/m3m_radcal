# Git Workflow Cheat Sheet

## Daily workflow

```bash
git pull                        # always start by pulling latest
# ... make changes ...
git add src/m3m_radcal/foo.py tests/test_foo.py
git commit -m "Fix vignette edge case for zero-exposure frames"
git push
```

## Essential commands

| Task | Command |
|---|---|
| See what's changed | `git status` |
| See line-by-line diff | `git diff` |
| Stage a specific file | `git add path/to/file.py` |
| Stage all changes | `git add .` |
| Commit with message | `git commit -m "message"` |
| Push to GitHub | `git push` |
| Pull latest from GitHub | `git pull` |
| See recent commits | `git log --oneline -10` |
| See which branch you're on | `git branch` |

## Syncing between two computers

**Computer A (after finishing work):**
```bash
git add .
git commit -m "WIP: describe what you were doing"
git push
```

**Computer B (picking up where you left off):**
```bash
git pull
```

## If you accidentally commit a large file

```bash
# Undo the last commit (keeps your changes, just un-commits)
git reset HEAD~1

# Then add the file to .gitignore before re-committing
echo "the_big_file.TIF" >> .gitignore
git add .gitignore
git commit -m "Remove large file, add to gitignore"
```

If you already pushed it, ask for help — it requires rewriting history.

## Handling merge conflicts

Conflicts appear when both computers edited the same lines. Git marks them like this:

```
<<<<<<< HEAD
your version of the line
=======
the other computer's version
>>>>>>> origin/main
```

1. Open the file and pick which version to keep (delete the markers)
2. `git add the_file.py`
3. `git commit`

For this project, conflicts are unlikely since it's a single-user repo — they'd only happen if you edited on both machines without pulling first.
