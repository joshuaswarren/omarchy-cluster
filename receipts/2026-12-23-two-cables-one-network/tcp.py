"""tcp.py serve IP[%DEV] PORT | connect IP PORT [--src IP] [--dev NAME]: one TCP round trip, or why not."""
import socket
import sys

SO_BINDTODEVICE = getattr(socket, "SO_BINDTODEVICE", 25)


def serve(where, port):
    ip, _, dev = where.partition("%")
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if dev:
        s.setsockopt(socket.SOL_SOCKET, SO_BINDTODEVICE, dev.encode())
    s.bind((ip, port))
    s.listen(4)
    print("listening", flush=True)
    while True:
        c, peer = s.accept()
        c.sendall(b"hello from " + c.getsockname()[0].encode())
        c.close()


def connect(ip, port, src=None, dev=None):
    s = socket.socket()
    s.settimeout(2.0)
    try:
        if dev:
            s.setsockopt(socket.SOL_SOCKET, SO_BINDTODEVICE, dev.encode())
        if src:
            s.bind((src, 0))
        s.connect((ip, port))
        got = s.recv(64).decode()
        print("OK   from %s: %s" % (s.getsockname()[0], got))
    except OSError as e:
        print("FAIL %s" % (e,))
    finally:
        s.close()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "serve":
        serve(a[1], int(a[2]))
    else:
        opts = dict(zip(a[3::2], a[4::2]))
        connect(a[1], int(a[2]), opts.get("--src"), opts.get("--dev"))
