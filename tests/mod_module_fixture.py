"""Build a minimal mod module (a subsdk NSO of our own code, no game data) to try mod_code with a real build.

Its DT_INIT prints one line through svcOutputDebugString, which the runtime logs, and returns; the line's address comes
from a relocated word, so a module that was not relocated prints nothing useful.

    python tests/mod_module_fixture.py <out>/subsdk9 [--clang C:/msys64/ucrt64/bin/clang]
"""
import argparse
import hashlib
import struct
import subprocess
import tempfile
from pathlib import Path

MESSAGE = 'mod_module_fixture: DT_INIT of the test module ran\n'

# One section holding the whole image, each segment on its own page, so the assembler resolves every offset itself and
# no ELF linker is needed (MSYS2's lld links PE only).
ASM = r'''
head:
    b mod_init
    .word mod0 - head
mod0:
    .ascii "MOD0"
    .word dynamic - mod0, bss - mod0, bss - mod0, 0, 0, bss - mod0
mod_init:
    ldr x0, message_at
    mov x1, #LENGTH
    svc #0x27
    ret
text_end:

    .balign 0x1000
ro:
message:
    .ascii "MESSAGE"
    .balign 8
hash:       .word 1, 1, 0, 0              // one bucket, one (null) symbol
symtab:     .zero 24
strtab:     .byte 0
    .balign 8
rela:       .quad message_at - head, 1027, message - head   // R_AARCH64_RELATIVE
ro_end:

    .balign 0x1000
data:
dynamic:    // DT_INIT, DT_HASH, DT_STRTAB, DT_SYMTAB, DT_RELA, DT_RELASZ, DT_NULL
    .quad 12, mod_init - head, 4, hash - head, 5, strtab - head, 6, symtab - head, 7, rela - head, 8, 24, 0, 0
message_at: .quad 0
data_end:
bss:
    .quad text_end - head, ro - head, ro_end - head, data - head, data_end - head   // read by nso(), not loaded
'''


def nso(image):
    """The assembled image, its segment bounds in its last 40 bytes, as an uncompressed NSO0."""
    text_end, ro, ro_end, data, data_end = struct.unpack('<5Q', image[-40:])
    header, body = bytearray(0x100), b''
    header[:4] = b'NSO0'
    for i, (address, end) in enumerate(((0, text_end), (ro, ro_end), (data, data_end))):
        segment = image[address:end]
        struct.pack_into('<III', header, 0x10 + i * 0x10, 0x100 + len(body), address, len(segment))
        struct.pack_into('<I', header, 0x60 + i * 4, len(segment))
        header[0xA0 + i * 0x20:0xC0 + i * 0x20] = hashlib.sha256(segment).digest()
        body += segment
    struct.pack_into('<I', header, 0x3C, 0x10)   # .bss
    header[0x40:0x54] = hashlib.sha1(body).digest()   # build id
    return bytes(header) + body


def text_of(elf):
    """.text of an ELF64 object that needs no relocation."""
    shoff, = struct.unpack_from('<Q', elf, 0x28)
    size, count, names = struct.unpack_from('<HHH', elf, 0x3A)
    sections = [struct.unpack_from('<IIQQQQ', elf, shoff + i * size) for i in range(count)]
    strings = sections[names][4]
    named = {elf[strings + s[0]:elf.index(b'\0', strings + s[0])]: elf[s[4]:s[4] + s[5]] for s in sections}
    assert b'.rela.text' not in named, 'the assembler left relocations'
    return named[b'.text']


def build(out, clang):
    escaped = MESSAGE.replace('\n', '\\n')
    with tempfile.TemporaryDirectory() as tmp:
        src, obj = Path(tmp) / 'm.s', Path(tmp) / 'm.o'
        src.write_text(ASM.replace('LENGTH', str(len(MESSAGE))).replace('MESSAGE', escaped))
        subprocess.run([clang, '--target=aarch64-none-elf', '-c', src, '-o', obj], check=True)
        Path(out).write_bytes(nso(text_of(obj.read_bytes())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out', type=Path)
    ap.add_argument('--clang', default='C:/msys64/ucrt64/bin/clang.exe')
    args = ap.parse_args()
    build(args.out, args.clang)
