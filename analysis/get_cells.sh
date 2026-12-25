#!/bin/bash
# Download the saved evaluation runs (the cell bundle) from the GitHub release, check the checksum and unpack them
# to analysis/cells/data/, where run_all.sh, cells/rerun_cell.py and upstream/ find them without further setup.
# usage: ./get_cells.sh          the runs, about 150 MB, enough for every number and figure in the paper
#        ./get_cells.sh --logs   also the complete message logs of the credit test, about 690 MB more
set -euo pipefail
cd "$(dirname "$0")"

RELEASE="https://github.com/MosheKash/Kilobot-GNN/releases/download/v1.0"
CELLS_URL="${KILOBOT_CELLS_URL:-$RELEASE/kilobot-gnn-cells.tar.gz}"
CELLS_SHA256="54168d07232919506c8c8720477f0992811bdc5933bde2b3109df6022ae9f02b"
LOGS_URL="${KILOBOT_LOGS_URL:-$RELEASE/kilobot-gnn-credit-logs.tar.gz}"
LOGS_SHA256="95b8789211e183c6b4587d3cc7abf290ed99df521f25b7ea68969bbca3b5d438"
DEST=cells/data

case "${1:-}" in
    ""|--logs) ;;
    *) echo "usage: ./get_cells.sh [--logs]" >&2; exit 2 ;;
esac

# fetch URL SHA256 SIZE LISTING: LISTING is the file list inside the archive; finding it means the archive is unpacked
fetch() {
    local url="$1" sha256="$2" size="$3" listing="$DEST/kilobot-gnn-cells/$4" file got
    file="$DEST/$(basename "$url")"
    if [ -f "$listing" ]; then
        echo "already unpacked in analysis/$DEST/kilobot-gnn-cells ($4)"
        return
    fi
    mkdir -p "$DEST"

    echo "downloading $url (about $size)"
    if command -v curl >/dev/null; then
        curl -fL --progress-bar -o "$file" "$url"
    else
        wget -O "$file" "$url"
    fi

    echo "checking the checksum"
    if command -v sha256sum >/dev/null; then
        got=$(sha256sum "$file" | cut -d' ' -f1)
    else
        got=$(shasum -a 256 "$file" | cut -d' ' -f1)
    fi
    if [ "$got" != "$sha256" ]; then
        echo "checksum mismatch: expected $sha256, got $got" >&2
        echo "the download is incomplete or is not the released file; delete $file and try again" >&2
        exit 1
    fi

    echo "unpacking"
    tar xzf "$file" -C "$DEST"
    rm "$file"
    echo "done: analysis/$DEST/kilobot-gnn-cells ($(wc -l < "$listing") files)"
}

fetch "$CELLS_URL" "$CELLS_SHA256" "150 MB" manifest.txt
if [ "${1:-}" = "--logs" ]; then
    fetch "$LOGS_URL" "$LOGS_SHA256" "690 MB" credit_logs.txt
fi
