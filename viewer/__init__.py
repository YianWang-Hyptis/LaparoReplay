from contextlib import contextmanager

_active = None


def options(parser):
    parser.add_argument("--viewer", type=int, nargs="?", const=8765, metavar="PORT")
    parser.add_argument("--viewer-every", type=int, default=250)
    parser.add_argument("--viewer-frame", type=int, default=0)


@contextmanager
def preview(args, output):
    global _active
    if args.viewer is None:
        yield
        return
    from .server import Server, Stream

    stream = Stream(output, args.viewer_every, args.viewer_frame)
    with Server(stream, args.viewer) as server:
        stream.folder.mkdir(mode=0o700)
        stream.online = True
        server.start()
        _active = stream
        try:
            yield
        finally:
            _active = None
            server.close()


def tick(step, pc, phase, loss=None):
    global _active
    if _active is None:
        return
    try:
        _active.capture(step, pc, phase, loss)
    except Exception as e:
        print("Preview paused:", repr(e), flush=True)
        _active.error = str(e)
        _active = None
