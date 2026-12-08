#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_SKILLS_DIR="${SCRIPT_DIR}/skills"

ACTION="install"
TOOL="all"
TARGET_DIR="."

usage() {
  cat <<'EOF'
Usage: ./install.sh [install|uninstall] [--tool all|claude|cursor] [--target <project_dir>]

Targets (scoped strictly to <project_dir>):
  claude  -> <project_dir>/.claude/skills/<skill-name>/SKILL.md (and scripts/)
  cursor  -> <project_dir>/.cursor/rules/<skill-name>.mdc (Cursor Rules Adapter)
  all     -> Both claude and cursor targets (default)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    install|uninstall)
      ACTION="$1"
      shift
      ;;
    --tool)
      [[ $# -lt 2 ]] && { echo "ERROR: --tool requires an argument." >&2; exit 1; }
      TOOL="$2"
      shift 2
      ;;
    --target)
      [[ $# -lt 2 ]] && { echo "ERROR: --target requires a directory path." >&2; exit 1; }
      TARGET_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

case "$TOOL" in
  all|claude|cursor) ;;
  *) echo "ERROR: Invalid --tool '$TOOL'. Must be all, claude, or cursor." >&2; exit 1 ;;
esac

if [[ ! -d "$SOURCE_SKILLS_DIR" ]]; then
  echo "ERROR: Source skills directory not found at: $SOURCE_SKILLS_DIR" >&2
  exit 1
fi

if [[ ! -d "$TARGET_DIR" ]]; then
  echo "ERROR: Target project directory does not exist: $TARGET_DIR" >&2
  exit 1
fi

TARGET_ABS="$(cd "$TARGET_DIR" && pwd)"

extract_description() {
  awk '
    BEGIN { in_fm=0 }
    NR==1 && $0=="---" { in_fm=1; next }
    in_fm && $0=="---" { exit }
    in_fm && /^description:/ {
      sub(/^description:[[:space:]]*/, "", $0)
      sub(/[[:space:]]+$/, "", $0)
      print $0
      exit
    }
  ' "$1"
}

strip_frontmatter() {
  awk '
    BEGIN { in_fm=0; done_fm=0 }
    NR==1 && $0=="---" { in_fm=1; next }
    in_fm && !done_fm && $0=="---" { done_fm=1; next }
    in_fm && !done_fm { next }
    { print }
  ' "$1"
}

install_skill() {
  local skill_dir="$1"
  local skill_name
  skill_name="$(basename "$skill_dir")"
  local skill_md="${skill_dir}/SKILL.md"

  [[ ! -f "$skill_md" ]] && return 0

  if [[ "$TOOL" == "all" || "$TOOL" == "claude" ]]; then
    local dest_claude="${TARGET_ABS}/.claude/skills/${skill_name}"
    rm -rf "$dest_claude"
    mkdir -p "$dest_claude"
    cp -R "${skill_dir}/." "$dest_claude/"
    echo "[installed][claude] ${dest_claude}/SKILL.md"
  fi

  if [[ "$TOOL" == "all" || "$TOOL" == "cursor" ]]; then
    local rules_dir="${TARGET_ABS}/.cursor/rules"
    local dest_mdc="${rules_dir}/${skill_name}.mdc"
    local desc
    desc="$(extract_description "$skill_md")"
    [[ -z "$desc" ]] && desc="8GB VRAM ML constraint and troubleshooting rule (${skill_name})."

    mkdir -p "$rules_dir"
    {
      echo "---"
      echo "description: ${desc}"
      echo "globs:"
      echo "alwaysApply: false"
      echo "---"
      echo ""
      echo "> **Cursor Rules Adapter**: Adapted from \`skills/${skill_name}/SKILL.md\` for Cursor \`.cursor/rules/*.mdc\` (not a native Agent Skill runtime)."
      strip_frontmatter "$skill_md"
    } > "$dest_mdc"
    echo "[installed][cursor] ${dest_mdc}"
  fi
}

uninstall_skill() {
  local skill_dir="$1"
  local skill_name
  skill_name="$(basename "$skill_dir")"

  if [[ "$TOOL" == "all" || "$TOOL" == "claude" ]]; then
    local dest_claude="${TARGET_ABS}/.claude/skills/${skill_name}"
    if [[ -d "$dest_claude" ]]; then
      rm -rf "$dest_claude"
      echo "[removed][claude] ${dest_claude}"
    fi
  fi

  if [[ "$TOOL" == "all" || "$TOOL" == "cursor" ]]; then
    local dest_mdc="${TARGET_ABS}/.cursor/rules/${skill_name}.mdc"
    if [[ -f "$dest_mdc" ]]; then
      rm -f "$dest_mdc"
      echo "[removed][cursor] ${dest_mdc}"
    fi
  fi
}

for skill_path in "${SOURCE_SKILLS_DIR}"/*; do
  [[ -d "$skill_path" ]] || continue
  if [[ "$ACTION" == "install" ]]; then
    install_skill "$skill_path"
  else
    uninstall_skill "$skill_path"
  fi
done

if [[ "$ACTION" == "uninstall" ]]; then
  rmdir "${TARGET_ABS}/.claude/skills" 2>/dev/null || true
  rmdir "${TARGET_ABS}/.claude" 2>/dev/null || true
  rmdir "${TARGET_ABS}/.cursor/rules" 2>/dev/null || true
  rmdir "${TARGET_ABS}/.cursor" 2>/dev/null || true
fi
