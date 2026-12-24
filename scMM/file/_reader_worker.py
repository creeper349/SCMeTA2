"""Internal stdio worker for a single leased RAW file at a time."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    from ._native_frames import NativeFrames
    from ._shared_raw import SharedReader, bindings
    from ._reader_pool import receive, send

    api = bindings()
    reader = None
    try:
        while True:
            msg = receive(incoming)
            op = msg["op"]
            arrays, header = (), {}
            if op == "read" and reader is None:
                dest, path = Path(msg["dest"]), Path(msg["path"])
                frames = SimpleNamespace(bounds=tuple(msg["bounds"]), resolution=msg["resolution"])
                store = NativeFrames(dest.parent, int(dest.stem.split("-")[-1]), path, frames)
                if (store.file != dest or dest.exists() or path.suffix.lower() != ".raw"
                        or list(store.version) != msg["version"]):
                    raise ValueError("Stale or invalid RAW request")
                os.environ["SCMETA_RAW_READER"] = msg["mode"]
                reader = SharedReader(store, msg["workers"], api)
                info, arrays = reader.read_arrays(msg["target"], msg["ppm"])
                header.update(info=info, lite=reader.used_lite)
            elif op == "sum" and reader is not None:
                result = reader.sum(msg["selected"], store.source, msg["points"], msg["tic"])
                if result is not None:
                    arrays = tuple(a for a in result if a is not None)
            elif op == "close" and reader is not None:
                reader.close()
                reader = store = result = None
            else:
                raise ValueError("Invalid RAW worker state")
            send(outgoing, header, arrays)
            arrays = ()
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        send(outgoing, {"error": str(error)})
    finally:
        if reader is not None:
            reader.close()


if __name__ == "__main__":
    main()

