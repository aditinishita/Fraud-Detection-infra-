# security/encryption.py
# v7 — PII encryption, key management, and deterministic encryption for consistent anonymization

import os
import base64
import logging
from typing import Optional, Tuple, Dict, Any
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import hashes, hmac, padding
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.backends import default_backend
import secrets

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Configuration (load from environment or secure store)
# ------------------------------------------------------------------------------

class EncryptionConfig:
    """Configuration for encryption settings."""
    def __init__(
        self,
        master_key: Optional[bytes] = None,
        key_derivation_iterations: int = 100000,
        deterministic_salt: Optional[bytes] = None,
        encryption_algorithm: str = "AES-256-GCM",
    ):
        self.master_key = master_key or self._load_master_key()
        self.key_derivation_iterations = key_derivation_iterations
        self.deterministic_salt = deterministic_salt or os.environ.get(
            "ENCRYPTION_DETERMINISTIC_SALT", "fraud-ring-salt-v1"
        ).encode('utf-8')
        self.encryption_algorithm = encryption_algorithm

    def _load_master_key(self) -> bytes:
        """Load master key from environment or secure storage."""
        key_b64 = os.environ.get("ENCRYPTION_MASTER_KEY")
        if key_b64:
            return base64.b64decode(key_b64)
        # Fallback: generate a random key (only for development)
        logger.warning("No ENCRYPTION_MASTER_KEY set; generating random key (insecure)")
        return secrets.token_bytes(32)


# ------------------------------------------------------------------------------
# Key Derivation
# ------------------------------------------------------------------------------

def derive_key(master_key: bytes, salt: bytes, iterations: int = 100000) -> bytes:
    """Derive a key using PBKDF2-HMAC-SHA256."""
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=iterations,
        backend=default_backend()
    )
    return kdf.derive(master_key)


# ------------------------------------------------------------------------------
# AES-GCM encryption (authenticated)
# ------------------------------------------------------------------------------

def encrypt_aes_gcm(data: bytes, key: bytes) -> Tuple[bytes, bytes, bytes]:
    """
    Encrypt data using AES-256-GCM.

    Returns:
        (ciphertext, nonce, tag)
    """
    nonce = secrets.token_bytes(12)  # 96-bit nonce recommended for GCM
    cipher = Cipher(algorithms.AES(key), modes.GCM(nonce), backend=default_backend())
    encryptor = cipher.encryptor()
    ciphertext = encryptor.update(data) + encryptor.finalize()
    return ciphertext, nonce, encryptor.tag


def decrypt_aes_gcm(ciphertext: bytes, key: bytes, nonce: bytes, tag: bytes) -> bytes:
    """Decrypt AES-GCM data."""
    cipher = Cipher(algorithms.AES(key), modes.GCM(nonce, tag), backend=default_backend())
    decryptor = cipher.decryptor()
    return decryptor.update(ciphertext) + decryptor.finalize()


# ------------------------------------------------------------------------------
# Deterministic encryption (for consistent anonymization of IDs)
# ------------------------------------------------------------------------------

class DeterministicEncryptor:
    """
    Deterministic encryption using AES in ECB mode with a fixed IV.
    WARNING: Deterministic encryption leaks frequency information. Use only for
    consistent anonymization of identifiers, not for sensitive content.
    """
    def __init__(self, key: bytes):
        self.key = key
        self.cipher = Cipher(algorithms.AES(key), modes.ECB(), backend=default_backend())

    def encrypt(self, plaintext: bytes) -> bytes:
        """Encrypt with padding to AES block size."""
        padder = padding.PKCS7(128).padder()
        padded = padder.update(plaintext) + padder.finalize()
        encryptor = self.cipher.encryptor()
        return encryptor.update(padded) + encryptor.finalize()

    def decrypt(self, ciphertext: bytes) -> bytes:
        """Decrypt and remove padding."""
        decryptor = self.cipher.decryptor()
        decrypted = decryptor.update(ciphertext) + decryptor.finalize()
        unpadder = padding.PKCS7(128).unpadder()
        return unpadder.update(decrypted) + unpadder.finalize()


# ------------------------------------------------------------------------------
# Main encryption service
# ------------------------------------------------------------------------------

class EncryptionService:
    """
    Centralized service for PII encryption and decryption.
    Uses a master key and derived keys per purpose.
    """

    def __init__(self, config: Optional[EncryptionConfig] = None):
        self.config = config or EncryptionConfig()
        self._deterministic_key = derive_key(
            self.config.master_key,
            self.config.deterministic_salt,
            self.config.key_derivation_iterations
        )
        self._deterministic_encryptor = DeterministicEncryptor(self._deterministic_key)

    def encrypt_pii(self, plaintext: str) -> str:
        """
        Encrypt a PII string (phone, email) using AES-GCM.
        Returns base64-encoded encrypted payload with nonce and tag.
        Format: base64(nonce + tag + ciphertext)
        """
        key = derive_key(
            self.config.master_key,
            b"pii_encryption",
            self.config.key_derivation_iterations
        )
        ciphertext, nonce, tag = encrypt_aes_gcm(plaintext.encode('utf-8'), key)
        # Combine: nonce (12) + tag (16) + ciphertext
        combined = nonce + tag + ciphertext
        return base64.b64encode(combined).decode('ascii')

    def decrypt_pii(self, encrypted: str) -> str:
        """
        Decrypt a PII string.
        """
        key = derive_key(
            self.config.master_key,
            b"pii_encryption",
            self.config.key_derivation_iterations
        )
        data = base64.b64decode(encrypted)
        nonce = data[:12]
        tag = data[12:28]
        ciphertext = data[28:]
        plain = decrypt_aes_gcm(ciphertext, key, nonce, tag)
        return plain.decode('utf-8')

    def deterministic_encrypt(self, identifier: str) -> str:
        """
        Deterministically encrypt an identifier (e.g., user_id, device_id)
        for consistent anonymization across the system.
        Returns base64-encoded ciphertext.
        """
        # Pad to ensure consistent length
        ciphertext = self._deterministic_encryptor.encrypt(identifier.encode('utf-8'))
        return base64.b64encode(ciphertext).decode('ascii')

    def deterministic_decrypt(self, encrypted: str) -> str:
        """
        Decrypt a deterministically encrypted identifier.
        """
        ciphertext = base64.b64decode(encrypted)
        plain = self._deterministic_encryptor.decrypt(ciphertext)
        return plain.decode('utf-8')

    def hash_for_index(self, identifier: str) -> str:
        """
        Create a hash for indexing (e.g., for partition keys) without exposing raw PII.
        Uses HMAC-SHA256 with a purpose-specific key.
        """
        key = derive_key(
            self.config.master_key,
            b"index_hash",
            self.config.key_derivation_iterations
        )
        h = hmac.HMAC(key, hashes.SHA256(), backend=default_backend())
        h.update(identifier.encode('utf-8'))
        return base64.b64encode(h.finalize())[:24].decode('ascii')


# ------------------------------------------------------------------------------
# Singleton instance (for convenience)
# ------------------------------------------------------------------------------

_default_service: Optional[EncryptionService] = None

def get_encryption_service() -> EncryptionService:
    """Get or create the default encryption service."""
    global _default_service
    if _default_service is None:
        _default_service = EncryptionService()
    return _default_service


def encrypt_pii(plaintext: str) -> str:
    """Convenience function to encrypt PII."""
    return get_encryption_service().encrypt_pii(plaintext)


def decrypt_pii(encrypted: str) -> str:
    """Convenience function to decrypt PII."""
    return get_encryption_service().decrypt_pii(encrypted)


def deterministic_encrypt(identifier: str) -> str:
    """Convenience for deterministic encryption."""
    return get_encryption_service().deterministic_encrypt(identifier)


def deterministic_decrypt(encrypted: str) -> str:
    """Convenience for deterministic decryption."""
    return get_encryption_service().deterministic_decrypt(encrypted)


def hash_for_index(identifier: str) -> str:
    """Convenience for index hashing."""
    return get_encryption_service().hash_for_index(identifier)


# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------