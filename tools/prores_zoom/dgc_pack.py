#!/usr/bin/env python3
"""Wrap compiled DarwiNN packages (DGC0) into a TFLite model of `edgetpu-custom-op-2` nodes, the format of
GCam's own precompiled TPU models (e.g. lancet_alpha_v2-p23.tflite for Tensor G3). Such a model runs on the
TPU without the on-device compiler service.

The custom op's custom_options are a flatbuffer: root { 0: [ { 0: int 16 (wrapper version), 1: [ubyte] DGC0 } ] },
with the DGC0 bytes 16-byte aligned.

A compiled package names its inputs and outputs after the TFLite tensors it was compiled from
(e.g. serving_default_x:0), so every piece is renamed before it is compiled (rename_io) and the pieces are
chained by tensor name (assemble).

Library: rename_io, cache_body, wrap, assemble. CLI:
  dgc_pack.py wrap PIECE.tflite CACHE_FILE OUT.tflite     one piece -> one custom-op model
"""
import struct
import sys

import flatbuffers
import numpy as np
from tensorflow.lite.python import schema_py_generated as S

CUSTOM = 32
OP_NAME = b"edgetpu-custom-op-2"
WRAPPER_VERSION = 16


def _model(buf):
    return S.ModelT.InitFromObj(S.Model.GetRootAsModel(buf, 0))


def _aligned_bytes(b, data, align=16):
    b.StartVector(1, len(data), align)
    b.head = b.head - len(data)
    b.Bytes[b.head:b.head + len(data)] = data
    return b.EndVector()


def _finish(b, root, ident=None):
    b.Finish(root, file_identifier=ident)
    return bytes(b.Output())


def rename_io(buf, names):
    """names: {signature key: tensor name} for the inputs and outputs of the (single) signature."""
    m = _model(buf)
    sg = m.subgraphs[0]
    sg.name = b"main"
    sd = m.signatureDefs[0]
    for t in list(sd.inputs) + list(sd.outputs):
        k = t.name.decode()
        if k in names:
            sg.tensors[t.tensorIndex].name = names[k].encode()
    b = flatbuffers.Builder(len(buf) + 1024)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def io_tensors(buf):
    """[(name, shape, type)] of the subgraph inputs and outputs."""
    sg = _model(buf).subgraphs[0]
    t = lambda i: (sg.tensors[i].name.decode(), list(sg.tensors[i].shape), sg.tensors[i].type)
    return [t(i) for i in sg.inputs], [t(i) for i in sg.outputs]


def _varint(b, o):
    v = s = 0
    while True:
        c = b[o]
        o += 1
        v |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return v, o


def cache_body(path):
    """The compiled package inside a compiler cache file: u32 header length, header proto
    (field 5 = package size), package, then the compile options."""
    d = open(path, "rb").read()
    hl = struct.unpack_from("<I", d, 0)[0]
    o, size = 4, None
    while o < 4 + hl:
        key, o = _varint(d, o)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, o = _varint(d, o)
            if f == 5:
                size = v
        elif wt == 2:
            ln, o = _varint(d, o)
            o += ln
        else:
            raise ValueError("unexpected wire type %d in cache header" % wt)
    body = d[4 + hl:4 + hl + size]
    assert body[4:8] == b"DGC0", body[:8]
    return body


def wrap(dgc):
    """custom_options for one edgetpu-custom-op-2 node."""
    b = flatbuffers.Builder(len(dgc) + 256)
    data = _aligned_bytes(b, dgc)
    b.StartObject(2)
    b.PrependUOffsetTRelativeSlot(1, data, 0)
    b.PrependInt32Slot(0, WRAPPER_VERSION, 0)
    e = b.EndObject()
    b.StartVector(4, 1, 4)
    b.PrependUOffsetTRelative(e)
    vec = b.EndVector()
    b.StartObject(1)
    b.PrependUOffsetTRelativeSlot(0, vec, 0)
    return _finish(b, b.EndObject())


class _CustomOp(S.OperatorT):
    """An operator whose (large) custom_options are written 16-byte aligned, without a Python list."""

    def __init__(self, opcode, inputs, outputs, options):
        super().__init__()
        self.opcodeIndex, self.inputs, self.outputs, self.raw = opcode, inputs, outputs, options

    def Pack(self, b):
        S.OperatorStartInputsVector(b, len(self.inputs))
        for i in reversed(self.inputs):
            b.PrependInt32(i)
        ins = b.EndVector()
        S.OperatorStartOutputsVector(b, len(self.outputs))
        for i in reversed(self.outputs):
            b.PrependInt32(i)
        outs = b.EndVector()
        co = _aligned_bytes(b, self.raw)
        S.OperatorStart(b)
        S.OperatorAddOpcodeIndex(b, self.opcodeIndex)
        S.OperatorAddInputs(b, ins)
        S.OperatorAddOutputs(b, outs)
        S.OperatorAddCustomOptions(b, co)
        S.OperatorAddCustomOptionsFormat(b, 0)
        return S.OperatorEnd(b)


def assemble(template, pieces):
    """template: the plain TFLite model being replaced (its I/O tensor names, signature and metadata are kept).
    pieces: [(piece_tflite, dgc_bytes)] in execution order; tensors are matched by name."""
    tm = _model(template)
    tsg = tm.subgraphs[0]
    m = S.ModelT()
    m.version, m.description = tm.version, tm.description
    m.operatorCodes = [S.OperatorCodeT()]
    oc = m.operatorCodes[0]
    oc.builtinCode = oc.deprecatedBuiltinCode = CUSTOM
    oc.customCode, oc.version = OP_NAME, 1
    m.buffers = [S.BufferT()]
    sg = S.SubGraphT()
    sg.name, sg.tensors, sg.operators = b"main", [], []
    index = {}

    def tensor(name, shape, ttype):
        if name not in index:
            t = S.TensorT()
            t.name, t.shape, t.type = name.encode(), np.array(shape, np.int32), ttype
            t.buffer = len(m.buffers)
            m.buffers.append(S.BufferT())
            index[name] = len(sg.tensors)
            sg.tensors.append(t)
        return index[name]

    for piece, dgc in pieces:
        ins, outs = io_tensors(piece)
        sg.operators.append(_CustomOp(0, [tensor(*t) for t in ins], [tensor(*t) for t in outs], wrap(dgc)))
    name_of = lambda i: tsg.tensors[i].name.decode()
    sg.inputs = [index[name_of(i)] for i in tsg.inputs]
    sg.outputs = [index[name_of(i)] for i in tsg.outputs]
    m.subgraphs = [sg]
    if tm.signatureDefs:
        m.signatureDefs = tm.signatureDefs
        for sd in m.signatureDefs:
            for t in list(sd.inputs) + list(sd.outputs):
                t.tensorIndex = index[name_of(t.tensorIndex)]
            sd.subgraphIndex = 0
    m.metadata = []
    for md in tm.metadata or []:
        if md.name == b"min_runtime_version":
            buf = tm.buffers[md.buffer]
            md.buffer = len(m.buffers)
            m.buffers.append(buf)
            m.metadata.append(md)
    size = sum(len(d) for _, d in pieces) + (1 << 20)
    b = flatbuffers.Builder(size)
    return _finish(b, m.Pack(b), b"TFL3")


def main():
    a = sys.argv[1:]
    if len(a) == 4 and a[0] == "wrap":
        piece = open(a[1], "rb").read()
        open(a[3], "wb").write(assemble(piece, [(piece, cache_body(a[2]))]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
