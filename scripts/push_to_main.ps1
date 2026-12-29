#Requires -Version 5.1
<#
.SYNOPSIS
    Stage, commit and push the current work to the target branch (default: main).

.DESCRIPTION
    A small helper for Windows contributors. Everything that used to be hardcoded
    is now a parameter or an environment variable:

      * repository path  -> -ProjectPath  (or $env:PYHARNESS_PROJECT_PATH, or the
                            current directory when run from inside the repo)
      * target branch    -> -Branch       (default: main)
      * remote           -> -Remote       (default: origin)
      * commit message   -> -CommitMessage

    Unlike the old script this version does NOT touch your global Git config and
    does NOT delete any remote branch unless you explicitly pass
    -DeleteOldRemoteBranch.

.EXAMPLE
    # From the repository root
    .\scripts\push_to_main.ps1 -CommitMessage "feat: add hybrid search"

.EXAMPLE
    # From anywhere, pointing at the repository explicitly
    .\scripts\push_to_main.ps1 -ProjectPath "C:\src\pyharness" -Branch main

.EXAMPLE
    # Also remove the legacy remote "master" branch after a successful push
    .\scripts\push_to_main.ps1 -CommitMessage "chore: sync to main" -DeleteOldRemoteBranch
#>
[CmdletBinding()]
param(
    [string]$ProjectPath = $(if ($env:PYHARNESS_PROJECT_PATH) { $env:PYHARNESS_PROJECT_PATH } else { (Get-Location).Path }),
    [string]$Branch = "main",
    [string]$Remote = "origin",
    [string]$CommitMessage = "chore: sync changes",
    [switch]$DeleteOldRemoteBranch
)

$ErrorActionPreference = "Stop"

function Assert-GitSuccess([string]$What) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: $What failed (exit code $LASTEXITCODE)." -ForegroundColor Red
        exit 1
    }
}

# 1. Move into the repository and make sure it is one.
Write-Host "[1/6] Using repository at $ProjectPath ..." -ForegroundColor Yellow
if (-not (Test-Path -LiteralPath $ProjectPath -PathType Container)) {
    Write-Host "ERROR: Directory not found: $ProjectPath" -ForegroundColor Red
    Write-Host "       Pass -ProjectPath or set PYHARNESS_PROJECT_PATH." -ForegroundColor DarkYellow
    exit 1
}
Set-Location -LiteralPath $ProjectPath
git rev-parse --is-inside-work-tree *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: $ProjectPath is not a Git repository." -ForegroundColor Red
    exit 1
}

# 2. Make sure we are on the target branch.
Write-Host "[2/6] Switching to branch '$Branch' ..." -ForegroundColor Yellow
$currentBranch = (git branch --show-current).Trim()
if ($currentBranch -eq $Branch) {
    Write-Host "  -> Already on '$Branch'." -ForegroundColor Green
} else {
    git show-ref --verify --quiet "refs/heads/$Branch"
    if ($LASTEXITCODE -eq 0) {
        git checkout $Branch
        Assert-GitSuccess "git checkout $Branch"
    } else {
        # No local branch yet: rename the current branch to the target name.
        git branch -m $Branch
        Assert-GitSuccess "git branch -m $Branch"
        Write-Host "  -> Renamed '$currentBranch' to '$Branch'." -ForegroundColor Green
    }
}

# 3. Stage and commit.
Write-Host "[3/6] Staging all changes (git add -A) ..." -ForegroundColor Yellow
git add -A
Assert-GitSuccess "git add -A"

Write-Host "[4/6] Committing ..." -ForegroundColor Yellow
git diff --cached --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "  -> Nothing to commit, continuing to push." -ForegroundColor DarkYellow
} else {
    git commit -m $CommitMessage
    Assert-GitSuccess "git commit"
}

# 5. Push to the remote branch.
Write-Host "[5/6] Pushing to '$Remote/$Branch' ..." -ForegroundColor Yellow
Write-Host "  NOTE: Git may prompt for your credentials on first push." -ForegroundColor DarkYellow
git push -u $Remote $Branch
Assert-GitSuccess "git push"

# 6. Optional cleanup of the legacy remote "master" branch.
if ($DeleteOldRemoteBranch -and $Branch -ne "master") {
    Write-Host "[6/6] Deleting legacy remote branch '$Remote/master' ..." -ForegroundColor Yellow
    git push $Remote --delete master
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  -> No remote 'master' branch to delete (or deletion not permitted)." -ForegroundColor DarkYellow
        $global:LASTEXITCODE = 0
    } else {
        Write-Host "  -> Remote 'master' deleted." -ForegroundColor Green
    }
} else {
    Write-Host "[6/6] Skipping remote branch cleanup (pass -DeleteOldRemoteBranch to enable)." -ForegroundColor DarkYellow
}

Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "DONE: pushed '$Branch' to '$Remote'." -ForegroundColor Green
Write-Host "Check the GitHub Actions page for CI status." -ForegroundColor Green
Write-Host "=====================================================" -ForegroundColor Cyan
