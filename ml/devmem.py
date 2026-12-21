# SPDX-License-Identifier: Apache-2.0
"""Explicit Linux netdev bind-rx for a dedicated CUDA buffer and a prepared RX queue."""
from contextlib import contextmanager
import mmap
import os
import socket
import struct
import sys

# UAPI linux/{netlink,genetlink,netdev}.h. All fields are native endian.
_HEADER = struct.Struct("=IHHII")
_GENERIC = struct.Struct("=BBH")
_ATTR = struct.Struct("=HH")
_NESTED = 1 << 15
_NETLINK_GENERIC = 16
_GENL_ID_CTRL, _CTRL_CMD_GETFAMILY = 16, 3
_NETDEV_CMD_BIND_RX = 13
_DMABUF_IFINDEX, _DMABUF_QUEUES, _DMABUF_FD, _DMABUF_ID = 1, 2, 3, 4
_QUEUE_ID, _QUEUE_TYPE, _RX = 1, 3, 0


def _attr(tag, body):
    size = _ATTR.size + len(body)
    return _ATTR.pack(size, tag) + body + bytes(-size % 4)


def _number(tag, n):
    return _attr(tag, struct.pack("=I", n))


def _request(sock, seq, family, cmd, attrs, wanted, fmt):
    """Single reply on a private socket. No multicast, multipart dump or ACK."""
    body = _GENERIC.pack(cmd, 1, 0) + attrs
    header = _HEADER.pack(_HEADER.size + len(body), family, 1, seq, 0)
    sock.sendto(header + body, (0, 0))
    data, _, flags, peer = sock.recvmsg(65536)
    if flags & socket.MSG_TRUNC or peer != (0, 0) or len(data) < _HEADER.size + 4:
        raise OSError("invalid netlink response")
    size, typ, flags, reply, _ = _HEADER.unpack_from(data)
    if reply != seq or size != len(data) or flags & 2:
        raise OSError("unexpected netlink datagram")
    if typ == 2:  # NLMSG_ERROR
        code, = struct.unpack_from("=i", data, _HEADER.size)
        if code < 0:
            raise OSError(-code, os.strerror(-code))
        raise OSError("missing netlink result")
    if typ != family:
        raise OSError("unexpected netlink family")
    pos = _HEADER.size + _GENERIC.size
    result = None
    while pos < size:
        if size - pos < _ATTR.size:
            raise OSError("short netlink attribute")
        n, tag = _ATTR.unpack_from(data, pos)
        if n < _ATTR.size or pos + n > size:
            raise OSError("invalid netlink length")
        if tag == wanted:
            if result is not None or n != _ATTR.size + struct.calcsize(fmt):
                raise OSError("invalid netlink result")
            result, = struct.unpack_from(fmt, data, pos + _ATTR.size)
        pos += (n + 3) & ~3
    if result is None or pos != size:
        raise OSError("incomplete netlink reply")
    return result


def _family(sock):
    return _request(sock, 1, _GENL_ID_CTRL, _CTRL_CMD_GETFAMILY, _attr(2, b"netdev\0"), 1, "=H")


def _bind(sock, family, index, queue, fd):
    record = _number(_QUEUE_ID, queue) + _number(_QUEUE_TYPE, _RX)
    attrs = (_number(_DMABUF_IFINDEX, index) + _number(_DMABUF_FD, fd)
             + _attr(_DMABUF_QUEUES | _NESTED, record))
    return _request(sock, 2, family, _NETDEV_CMD_BIND_RX, attrs, _DMABUF_ID, "=I")


def _export(buffer):
    import torch
    if (buffer.device.type != "cuda" or torch.version.hip or buffer.dtype != torch.uint8
            or buffer.layout != torch.strided or buffer.ndim != 1 or buffer.is_neg()
            or buffer.storage_offset() or not buffer.is_contiguous() or not buffer.numel()
            or buffer.untyped_storage().nbytes() != buffer.numel()
            or buffer.data_ptr() % mmap.PAGESIZE or buffer.numel() % mmap.PAGESIZE):
        raise ValueError("use a dedicated page-aligned CUDA byte allocation")
    from cuda.bindings import driver as cu
    from cuda_ml import _checked
    with torch.cuda.device(buffer.device):
        device = _checked(cu.cuCtxGetDevice())
        attr = cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED
        if not _checked(cu.cuDeviceGetAttribute(attr, device)):
            raise RuntimeError("CUDA device does not support DMA-BUF export")
        torch.cuda.synchronize(buffer.device)
        typ = cu.CUmemRangeHandleType.CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD
        fd = _checked(cu.cuMemGetHandleForAddressRange(buffer.data_ptr(), buffer.numel(), typ, 0))
        return int(fd)


@contextmanager
def rx_queue(interface, queue, buffer):
    """Borrow a dedicated idle queue. Close every RX socket before returning.

    Requires a prepared NIC, CAP_NET_ADMIN and exclusive use of the buffer
    throughout. Traffic steering and header split are the operator's policy.
    """
    if not sys.platform.startswith("linux") or type(queue) is not int or not 0 <= queue < 2**32:
        raise ValueError("expected Linux and an RX queue index")
    index = socket.if_nametoindex(interface)
    fd = _export(buffer)
    try:
        os.set_inheritable(fd, False)
        with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, _NETLINK_GENERIC) as control:
            control.settimeout(5)
            key = _bind(control, _family(control), index, queue, fd)
            yield {key: buffer}
            # Closing the control socket unbinds this queue, even on failure.
    finally:
        os.close(fd)
