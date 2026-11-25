import secrets

N = 1_000_000
OUT = "key_stream.txt"

bits = ''.join('1' if secrets.randbits(1) else '0' for _ in range(N))

with open(OUT, "w", encoding="utf-8") as f:
    f.write(bits)
    
OUT = "pseudo_stream.txt"

bits = ''.join('1' if secrets.randbits(1) else '0' for _ in range(N))

with open(OUT, "w", encoding="utf-8") as f:
    f.write(bits)
