"""Windows HTTPS endpoint for the LightPose SSH tunnel."""
import base64
import datetime as dt
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import socket
import ssl
import subprocess
import sys
import time
from urllib.parse import urlsplit

import win32crypt
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID, ExtendedKeyUsageOID

HOME_DIR = Path(os.environ["LOCALAPPDATA"]) / "LightPose"
PUBLIC_CA = HOME_DIR / "LightPose-Windows-CA.cer"
PORT = 8443
BOARD = "xilinx@192.168.3.1"
LOCAL = "127.0.0.1"
PEM = serialization.Encoding.PEM


def wifi_ip():
    command = """
    Get-NetIPConfiguration | Where-Object {
        $_.IPv4DefaultGateway -and $_.NetAdapter.HardwareInterface -and
        $_.NetAdapter.Status -eq 'Up'
    } | ForEach-Object { $_.IPv4Address.IPAddress }
    """
    addresses = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-Command", command], text=True
    ).split()
    if len(addresses) != 1:
        print("请选择手机所在局域网的电脑 IPv4 地址", addresses)
        choice = input("IPv4 > ").strip()
        if choice not in addresses:
            raise ValueError("未找到该局域网地址，请检查 Wi-Fi")
    else:
        choice = addresses[0]
    ip = ipaddress.IPv4Address(choice)
    if not ip.is_private or ip.is_loopback or ip.is_link_local:
        raise ValueError("请使用局域网 IPv4 地址")
    return str(ip)


def certificate(name, key, issuer, signer, days, ip=None):
    now = dt.datetime.now(dt.timezone.utc)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    ca = ip is None
    builder = (x509.CertificateBuilder().subject_name(subject)
               .issuer_name(subject if ca else issuer.subject)
               .public_key(key.public_key()).serial_number(x509.random_serial_number())
               .not_valid_before(now - dt.timedelta(minutes=10))
               .not_valid_after(now + dt.timedelta(days=days))
               .add_extension(x509.BasicConstraints(ca, 0 if ca else None), critical=True)
               .add_extension(x509.KeyUsage(True, False, False, False, False, ca, ca, False, False), True)
               .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
               .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(signer.public_key()), False))
    if not ca:
        builder = builder.add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip)]), False)
        builder = builder.add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False)
    return builder.sign(signer, hashes.SHA256())


def local_credentials(ip):
    # Keep the signing key encrypted by Windows for this user only.
    store = HOME_DIR / "issuer.dpapi"
    if store.exists():
        data = win32crypt.CryptUnprotectData(store.read_bytes(), None, None, None, 0)[1]
        saved = json.loads(data)
        key = serialization.load_pem_private_key(saved["key"].encode(), password=None)
        ca = x509.load_pem_x509_certificate(saved["cert"].encode())
    else:
        if PUBLIC_CA.exists():
            raise RuntimeError("已有根证书但缺少签名密钥，请找回 issuer.dpapi")
        key = ec.generate_private_key(ec.SECP256R1())
        ca = certificate("LightPose Windows CA", key, None, key, 1095)
        data = json.dumps(dict(key=key.private_bytes(PEM, serialization.PrivateFormat.PKCS8,
                          serialization.NoEncryption()).decode(), cert=ca.public_bytes(PEM).decode()))
        encrypted = win32crypt.CryptProtectData(data.encode(), "LightPose", None, None, None, 0)
        with store.open("xb") as file:
            file.write(encrypted)
    if ca.not_valid_after_utc <= dt.datetime.now(dt.timezone.utc):
        raise RuntimeError("LightPose Windows CA 已过期")
    PUBLIC_CA.write_bytes(ca.public_bytes(serialization.Encoding.DER))
    print("手机首次连接需信任此公开证书", PUBLIC_CA)
    print("SHA-256", ca.fingerprint(hashes.SHA256()).hex())
    server_key = ec.generate_private_key(ec.SECP256R1())
    cert = certificate(str(ip), server_key, ca, key, 90, ip)
    password = base64.urlsafe_b64encode(os.urandom(32))
    bundle = HOME_DIR / "server.pem"
    bundle.write_bytes(cert.public_bytes(PEM) + server_key.private_bytes(
        PEM, serialization.PrivateFormat.PKCS8, serialization.BestAvailableEncryption(password)))
    return bundle, None, password


def tls_context(address):
    HOME_DIR.mkdir(exist_ok=True)
    ip = ipaddress.IPv4Address(address)
    cert, key = HOME_DIR / "pose.crt", HOME_DIR / "pose.key"
    password = None
    if cert.exists() or key.exists():
        if not (cert.exists() and key.exists()):
            raise ValueError("请同时提供原来的 pose.crt 和 pose.key")
        leaf = x509.load_pem_x509_certificate(cert.read_bytes())
        names = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        now = dt.datetime.now(dt.timezone.utc)
        if ip not in names.get_values_for_type(x509.IPAddress) or not leaf.not_valid_before_utc <= now < leaf.not_valid_after_utc:
            raise ValueError("旧证书的 IP 或有效期不匹配。请更新证书或移走这两个文件后重试。")
        print("使用已有服务证书", cert)
    else:
        cert, key, password = local_credentials(ip)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(cert, key, password)
    return ctx


def available(port):
    conn = http.client.HTTPConnection(LOCAL, port, timeout=2)
    try:
        conn.request("GET", "/api/state")
        response = conn.getresponse()
        state = json.loads(response.read(4096))
        return response.status == 200 and isinstance(state, dict) and "session" in state and "mode" in state
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def tunnel():
    if available(8080):
        print("复用已连接的本机 8080 转发，请保持原 SSH 窗口打开。")
        return 8080, None
    port = 18080
    print("正在连接开发板，请按提示输入板端 SSH 密码。")
    process = subprocess.Popen(["ssh.exe", "-N", "-o", "ExitOnForwardFailure=yes",
        "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
        "-L", f"{LOCAL}:{port}:{LOCAL}:18765", BOARD])
    try:
        for _ in range(90):
            if process.poll() is not None:
                raise RuntimeError("SSH 连接失败，请检查网线、板卡地址及登录信息")
            if available(port):
                return port, process
            time.sleep(1)
        raise RuntimeError("未收到板端响应，请先在开发板运行 algorithm/start_phone.sh")
    except BaseException:
        process.terminate()
        process.wait()
        raise


class Proxy(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(15)
        self.request = self.server.context.wrap_socket(self.request, server_side=True)
        super().setup()

    def do_GET(self):
        self.forward(("/", "/api/state", "/api/joints", "/frame.jpg"))

    def do_POST(self):
        if self.headers.get("X-LightPose") != "1" or self.headers.get("Origin") != self.server.origin:
            return self.send_error(403)
        self.forward(("/api/mode", "/api/frame"))

    def forward(self, paths):
        if self.headers.get("Host") != self.server.origin[8:] or urlsplit(self.path).path not in paths:
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.send_error(400)
        if not 0 <= size <= 256 * 1024 or self.headers.get("Transfer-Encoding"):
            return self.send_error(413)
        headers = {k: self.headers[k] for k in
                   ("Content-Type", "X-LightPose", "X-Session", "X-Frame", "X-Crop") if k in self.headers}
        conn = http.client.HTTPConnection(LOCAL, self.server.port, timeout=35)
        try:
            conn.request(self.command, self.path, self.rfile.read(size), headers)
            result = conn.getresponse()
            data = result.read()
        except (OSError, http.client.HTTPException):
            return self.send_error(502, "Check SSH and LightPose board service")
        finally:
            conn.close()
        self.send_response(result.status)
        self.send_header("Content-Type", result.getheader("Content-Type", "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        if args and " 200 " not in fmt % args:
            super().log_message(fmt, *args)


def main():
    address = wifi_ip()
    with ThreadingHTTPServer((address, PORT), Proxy) as server:
        server.origin = f"https://{address}:{PORT}"
        server.context = tls_context(address)
        server.port, process = tunnel()
        try:
            print("手机与电脑连接同一 Wi-Fi，用浏览器打开", server.origin + "/")
            print("保持窗口打开，按 Ctrl+C 停止。")
            server.serve_forever()
        finally:
            if process is not None:
                process.terminate()
                process.wait()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        sys.exit(f"启动失败：{exc}")
