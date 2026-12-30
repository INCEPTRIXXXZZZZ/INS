"""Start the IBVAP Command Center over local HTTPS so phone browsers allow live QR camera streaming.

Generates a self-signed SAN certificate in `outputs/local_ssl/` (gitignored) covering
localhost, 127.0.0.1, and the host's active Wi-Fi LAN IP, then runs Uvicorn on 0.0.0.0:8000.
"""

from __future__ import annotations

import datetime
import ipaddress
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.qr_pair import _detect_lan_ip  # noqa: E402


def ensure_local_cert(out_dir: Path, lan_ip: str) -> tuple[Path, Path]:
    cert_path = out_dir / "cert.pem"
    key_path = out_dir / "key.pem"
    if cert_path.is_file() and key_path.is_file():
        return cert_path, key_path

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    out_dir.mkdir(parents=True, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, lan_ip)])
    sans = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
    ]
    if lan_ip != "127.0.0.1":
        sans.append(x509.IPAddress(ipaddress.IPv4Address(lan_ip)))
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


def main() -> None:
    import uvicorn

    app_target = os.getenv("APP_TARGET", "cloud_app:app")
    port = int(os.getenv("PORT", "8000"))
    lan_ip = _detect_lan_ip() or "127.0.0.1"
    cert_path, key_path = ensure_local_cert(PROJECT_ROOT / "outputs" / "local_ssl", lan_ip)
    print(f"Starting {app_target} over HTTPS:")
    print(f"  Laptop: https://127.0.0.1:{port}")
    print(f"  Phone : https://{lan_ip}:{port}")
    uvicorn.run(app_target, host="0.0.0.0", port=port, ssl_keyfile=str(key_path), ssl_certfile=str(cert_path))


if __name__ == "__main__":
    main()
