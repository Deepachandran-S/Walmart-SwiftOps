import streamlit as st
import numpy as np
import cv2
import web3
from web3 import Web3
import hashlib
import time
from PIL import Image
import imagehash

# Function to compute Hamming distance between two pHashes
def verify_phash_similarity(submitted_phash, stored_phash, threshold=10):
    try:
        submitted = imagehash.hex_to_hash(submitted_phash)
        stored = imagehash.hex_to_hash(stored_phash)
        hamming_distance = submitted - stored
        st.write(f"Hamming distance: {hamming_distance}")
        return hamming_distance <= threshold
    except Exception as e:
        st.error(f"Error in pHash comparison: {e}")
        return False

# Connect to local Hardhat blockchain
w3 = Web3(Web3.HTTPProvider('http://127.0.0.1:8545'))
contract_address = '0x5FbDB2315678afecb367f032d93F642f64180aa3'
with open(r'C:\Users\Asus\Downloads\Hackathon\Hackathon\contracts/IdentityVerification.abi', 'r') as f:
    contract_abi = f.read()
contract = w3.eth.contract(address=contract_address, abi=contract_abi)

# Simulate fingerprint data
def generate_mock_fingerprint_data():
    return hashlib.sha256("mock_fingerprint_data".encode('utf-8')).hexdigest()

# Generate combined biometric hash (image pHash + fingerprint)
def generate_biometric_hash(driver_address, selfie_file=None):
    try:
        checksum_address = w3.to_checksum_address(driver_address.strip())
        if selfie_file:
            # Read selfie image
            image = Image.open(selfie_file)
            # Generate perceptual hash (64-bit)
            facial_hash = str(imagehash.phash(image))
            fingerprint_data = generate_mock_fingerprint_data()
            hash_input = f"{checksum_address}:{facial_hash}:{fingerprint_data}"
        else:
            # Mock biometric data fallback
            mock_facial_hash = hashlib.sha256("mock_facial_data".encode('utf-8')).hexdigest()
            fingerprint_data = generate_mock_fingerprint_data()
            hash_input = f"{checksum_address}:{mock_facial_hash}:{fingerprint_data}"
            facial_hash = mock_facial_hash
        hash_input = hash_input.encode('utf-8').decode('utf-8').strip()
        hash_bytes = hashlib.sha256(hash_input.encode('utf-8')).digest()
        st.write(f"Hash input (raw): {repr(hash_input)}")
        st.write(f"Generated hash: {'0x' + hash_bytes.hex()}")
        return hash_bytes, facial_hash
    except ValueError as e:
        st.error(f"Invalid address in generate_biometric_hash: {e}")
        return None, None
    except Exception as e:
        st.error(f"Error processing biometrics: {e}")
        return None, None

# Streamlit app
def main():
    st.title("Spark Driver Identity Verification Prototype")

    # Initialize session state
    if 'role' not in st.session_state:
        st.session_state.role = 'Driver'
    if 'registered_address' not in st.session_state or not st.session_state.registered_address:
        try:
            st.session_state.registered_address = w3.to_checksum_address("0x15d34AAf54267DB7D7c367839AAf71A00a2C6A65")
        except ValueError:
            st.error("Default session state address is invalid.")
    if 'stored_phashes' not in st.session_state:
        st.session_state.stored_phashes = {}  # Store pHash per address

    role = st.selectbox("Select Role", ["Driver", "Admin"])
    st.session_state.role = role

    if role == "Driver":
        st.header("Driver Verification Dashboard")
        driver_address_input = st.text_input("Enter Driver Address (Ethereum)", value=st.session_state.registered_address)
        driver_address = None
        if driver_address_input and driver_address_input.strip():
            try:
                driver_address = w3.to_checksum_address(driver_address_input.strip())
                st.write(f"Driver address (normalized): {driver_address}")
            except ValueError:
                st.error("Invalid Ethereum address. Using default address.")
                driver_address = st.session_state.registered_address
                st.write(f"Driver address (normalized, default): {driver_address}")
        else:
            st.warning("Address cannot be empty. Using default address.")
            driver_address = st.session_state.registered_address
            st.write(f"Driver address (normalized, default): {driver_address}")

        st.write("Simulate periodic biometric verification (every 30 days)")
        selfie_file = st.file_uploader("Upload Selfie for Verification", type=["jpg", "png"])

        if st.button("Submit Biometric Verification"):
            if driver_address and isinstance(driver_address, str):
                combined_hash, submitted_phash = generate_biometric_hash(driver_address, selfie_file)
                if combined_hash:
                    combined_hash_hex = '0x' + combined_hash.hex()
                    try:
                        stored_hash = contract.functions.drivers(driver_address).call()[1]
                        stored_hash_hex = '0x' + stored_hash.hex()
                        stored_phash = st.session_state.stored_phashes.get(driver_address, None)
                        st.write(f"Stored hash: {stored_hash_hex}")
                        st.write(f"Submitted hash: {combined_hash_hex}")
                        if selfie_file and stored_phash:
                            # Check pHash similarity
                            if verify_phash_similarity(submitted_phash, stored_phash, threshold=40):
                                if combined_hash_hex != stored_hash_hex:
                                    # Update contract with new hash if similar
                                    st.warning("Similar selfie detected. Updating biometric hash.")
                                    tx_hash = contract.functions.updateDriver(driver_address, combined_hash).transact({'from': w3.eth.accounts[0]})
                                    st.session_state.stored_phashes[driver_address] = submitted_phash
                                    st.write(f"Driver updated! Transaction hash: {tx_hash.hex()}")
                                # Verify with transaction to update logs
                                tx_hash = contract.functions.verifyDriver(driver_address, combined_hash).transact({'from': w3.eth.accounts[0]})
                                st.success(f"Verification successful! Transaction hash: {tx_hash.hex()} Last verified: {time.ctime()}")
                            else:
                                st.error("Verification failed. Image differs significantly (Hamming distance > 10).")
                        else:
                            # Exact match for mock data or no stored pHash
                            if combined_hash_hex == stored_hash_hex:
                                tx_hash = contract.functions.verifyDriver(driver_address, combined_hash).transact({'from': w3.eth.accounts[0]})
                                st.success(f"Verification successful! Transaction hash: {tx_hash.hex()} Last verified: {time.ctime()}")
                            else:
                                st.error("Verification failed. No similar biometric data or mock data mismatch.")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                else:
                    st.error("Failed to generate biometric hash.")
            else:
                st.error("No valid driver address provided.")

    elif role == "Admin":
        st.header("Admin Verification Logs")
        driver_address_input = st.text_input("Check Driver Status (Ethereum Address)", value=st.session_state.registered_address)
        driver_address = None
        if driver_address_input and driver_address_input.strip():
            try:
                driver_address = w3.to_checksum_address(driver_address_input.strip())
                st.write(f"Driver address (normalized): {driver_address}")
            except ValueError:
                st.error("Invalid Ethereum address. Using default address.")
                driver_address = st.session_state.registered_address
                st.write(f"Driver address (normalized, default): {driver_address}")
        else:
            st.warning("Address cannot be empty. Using default address.")
            driver_address = st.session_state.registered_address
            st.write(f"Driver address (normalized, default): {driver_address}")

        if st.button("Check Status"):
            if driver_address and isinstance(driver_address, str):
                try:
                    is_active, last_verified = contract.functions.getDriverStatus(driver_address).call()
                    st.write(f"Driver Active: {is_active}")
                    st.write(f"Last Verified: {time.ctime(last_verified)}")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
            else:
                st.error("No valid driver address provided.")

        st.subheader("Register or Update Driver")
        new_driver_address_input = st.text_input("New Driver Address", value=st.session_state.registered_address)
        selfie_file = st.file_uploader("Upload Driver Selfie for Registration", type=["jpg", "png"])
        new_driver_address = None
        if new_driver_address_input and new_driver_address_input.strip():
            try:
                new_driver_address = w3.to_checksum_address(new_driver_address_input.strip())
                st.write(f"Registering address (normalized): {new_driver_address}")
            except ValueError:
                st.error("Invalid Ethereum address. Using default address.")
                new_driver_address = st.session_state.registered_address
                st.write(f"Registering address (normalized, default): {new_driver_address}")
        else:
            st.warning("Address cannot be empty. Using default address.")
            new_driver_address = st.session_state.registered_address
            st.write(f"Registering address (normalized, default): {new_driver_address}")

        if st.button("Register or Update Driver"):
            if new_driver_address and isinstance(new_driver_address, str):
                try:
                    biometric_hash, facial_phash = generate_biometric_hash(new_driver_address, selfie_file)
                    if biometric_hash:
                        try:
                            tx_hash = contract.functions.registerDriver(new_driver_address, biometric_hash).transact({'from': w3.eth.accounts[0]})
                            st.session_state.registered_address = new_driver_address
                            st.session_state.stored_phashes[new_driver_address] = facial_phash
                            st.success(f"Driver registered! Transaction hash: {tx_hash.hex()}")
                        except Exception as e:
                            if "Driver already registered" in str(e):
                                st.warning("Driver already registered. Updating biometric hash.")
                                tx_hash = contract.functions.updateDriver(new_driver_address, biometric_hash).transact({'from': w3.eth.accounts[0]})
                                st.session_state.registered_address = new_driver_address
                                st.session_state.stored_phashes[new_driver_address] = facial_phash
                                st.success(f"Driver updated! Transaction hash: {tx_hash.hex()}")
                            else:
                                raise e
                    else:
                        st.error("Failed to generate biometric hash.")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
            else:
                st.error("No valid driver address provided.")