import numpy as np
import pyldpc
import os

np.random.seed(42)

# --- Enhanced Global Configuration ---
N = 2560
D_V = 3
D_C = 5
SNR = 1000
DECODE_ITER = 200
# This single file will contain H, G, Original Msg, and Encoded Bits
SESSION_FILE = "ldpc_experiment_data.npz" 

def get_or_create_source_file(filename="message_ori.txt"):
    if not os.path.exists(filename):
        print(f"[System] {filename} not found, creating test file...")
        with open(filename, "w", encoding="utf-8") as f:
            f.write("This is a secret message used for LDPC testing. " * 50)
    return filename

def read_exact_bits(filename, required_k):
    with open(filename, "rb") as f:
        content = f.read()
    bits = np.unpackbits(np.frombuffer(content, dtype=np.uint8))
    
    if len(bits) < required_k:
        bits = np.tile(bits, int(np.ceil(required_k / len(bits)) + 1))
    
    # Random start index
    start_idx = np.random.randint(0, len(bits) - required_k)
    return bits[start_idx : start_idx + required_k]

def save_encoded_message_text(encoded_bits, filename="message.txt"):
    """Saves bitstring to text file for usage in stego application."""
    bit_string = ''.join(map(str, encoded_bits))
    with open(filename, "w") as f:
        f.write(bit_string)
    print(f"[Success] Text bitstream saved to {filename} (Length: {len(encoded_bits)})")

def encode_and_save_session():
    print("[System] Generating NEW LDPC matrices (Rate 0.4)...")
    
    # 1. Generate Matrices
    H, G = pyldpc.make_ldpc(N, D_V, D_C, systematic=True, sparse=True)
    k = G.shape[1]
    print(f"[Params] Code length n={N}, Actual payload k={k}")
    
    # 2. Prepare Data
    source_file = get_or_create_source_file()
    original_msg = read_exact_bits(source_file, k)
    
    # 3. Encode
    print("[System] Encoding data...")
    y_modulated = pyldpc.encode(G, original_msg, snr=SNR)
    encoded_bits = (y_modulated > 0).astype(int)
    
    # 4. Save EVERYTHING to one single session file
    print(f"[System] Saving all reproduction data to {SESSION_FILE}...")
    np.savez(SESSION_FILE, 
             H=H, 
             G=G, 
             original_msg=original_msg, 
             encoded_bits=encoded_bits)
    
    # 5. Also save text format for the stego tool input
    save_encoded_message_text(encoded_bits)
    
    return H, G, original_msg, encoded_bits

def simulate_channel_noise(encoded_bits, error_rate):
    noisy_bits = encoded_bits.copy()
    n_errors = 0
    for i in range(len(noisy_bits)):
        if np.random.random() < error_rate:
            noisy_bits[i] = 1 - noisy_bits[i]
            n_errors += 1
    print(f"[Channel] Simulated {n_errors} bit errors (BER: {n_errors/len(noisy_bits):.2%})")
    return noisy_bits

def correction_function(H, received_bits):
    received_signal = 2 * received_bits - 1
    m_corrected = pyldpc.decode(H, received_signal, snr=6, maxiter=DECODE_ITER)
    return np.array(m_corrected).astype(int)

def verify_transmission(original, decoded):
    min_len = min(len(original), len(decoded))
    errors = np.sum(original[:min_len] != decoded[:min_len])
    if errors == 0:
        print(f"✅ Self-Check Successful: All {min_len} bits match!")
    else:
        print(f"❌ Self-Check Failed: {errors} errors.")

if __name__ == "__main__":
    # 1. Encode and Save Session
    H, G, orig, enc = encode_and_save_session()
    
    # 2. Simple Self-Test
    print("\n--- Running Internal Self-Test ---")
    test_number = 100
    for i in range(test_number):
        noisy = simulate_channel_noise(enc, 0.08)
        dec = correction_function(H, noisy)
        verify_transmission(orig, dec)