"""Exercise the scan executable with pinned assets on a Unix host."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main(binary, model_dir):
    def scan(data, directory=model_dir, stdout=subprocess.PIPE):
        return subprocess.run([binary, directory], input=data, stdout=stdout,
                              stderr=subprocess.PIPE, timeout=30)

    text = b"Contact alice@example.com."
    good = scan(text)
    check(good.returncode == 0 and good.stdout.startswith(b"8\t25\tEmail\t"), "missing TSV detection")

    for data, expected in [(b"a" * 1048576 + "界".encode(), b"byte limit"),
                           (b"PRIVATE-MARKER\xff", b"invalid utf-8")]:
        result = scan(data)
        check(result.returncode != 0 and not result.stdout and expected in result.stderr, "incorrect input diagnostic")
        check(b"PRIVATE-MARKER" not in result.stderr and b"80, 82, 73" not in result.stderr, "diagnostic exposed input")

    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, "wb") as pipe:
        result = scan(text, stdout=pipe)
        check(result.returncode == 0 and not result.stderr, "closed output pipe must exit successfully")

    with tempfile.TemporaryDirectory() as directory:
        asset = Path(directory, "model_int8.onnx")
        os.mkfifo(asset)
        result = scan(b"", directory)
        check(result.returncode != 0 and os.fsencode(asset) in result.stderr and b"not a regular file" in result.stderr,
              "asset error must identify the special file")


if __name__ == "__main__":
    main(*sys.argv[1:])
