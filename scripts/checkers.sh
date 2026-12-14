#!/usr/bin/env bash
set -euo pipefail
fetch_checker() {
    local name=$1 repo=$2 commit=$3
    local dir=external/$name
    if [[ ! -e "$dir" ]]; then
        git init -q "$dir"
        git -C "$dir" remote add origin "https://github.com/$repo.git"
    fi
    if [[ "$(git -C "$dir" rev-parse --verify HEAD 2>/dev/null || true)" != "$commit" ]]; then
        git -C "$dir" fetch --depth 1 --filter=blob:none origin "$commit"
        if [[ $name == google-research ]]; then
            git -C "$dir" sparse-checkout set instruction_following_eval
        fi
        git -C "$dir" checkout --detach "$commit"
    fi
}
fetch_checker google-research google-research/google-research e6890f85757dd84e27ca6df2dd30651dafad28e0
fetch_checker IFBench allenai/IFBench 1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d
fetch_checker LiveCodeBench LiveCodeBench/LiveCodeBench 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24
python -m nltk.downloader punkt punkt_tab stopwords averaged_perceptron_tagger_eng
