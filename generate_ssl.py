#!/usr/bin/env python3
"""
Generate self-signed SSL certificate for HTTPS development server
This enables camera access in browsers that require secure contexts
"""

import ssl
import subprocess
import sys
import os

def generate_ssl_cert():
    """Generate self-signed SSL certificate"""
    try:
        # Try to use OpenSSL if available
        result = subprocess.run([
            'openssl', 'req', '-x509', '-newkey', 'rsa:4096', 
            '-keyout', 'server.key', '-out', 'server.crt',
            '-days', '365', '-nodes', '-subj',
            '/CN=localhost'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("SSL certificate generated successfully!")
            print("Files created: server.key, server.crt")
            return True
        else:
            print(f"OpenSSL error: {result.stderr}")
            return False
            
    except FileNotFoundError:
        # Fallback to Python's ssl module
        try:
            from cryptography import x509
            from cryptography.hazmat.primitives import hashes
            from cryptography.hazmat.primitives.asymmetric import rsa
            from cryptography.hazmat.primitives import serialization
            import datetime
            
            # Generate private key
            private_key = rsa.generate_private_key(
                public_exponent=65537,
                key_size=2048,
            )
            
            # Create certificate
            subject = x509.Name([
                x509.NameAttribute(x509.NameOID.COMMON_NAME, "localhost"),
            ])
            
            cert = x509.CertificateBuilder().subject_name(
                subject
            ).issuer_name(
                subject
            ).public_key(
                private_key.public_key()
            ).serial_number(
                x509.random_serial_number()
            ).not_valid_before(
                datetime.datetime.utcnow()
            ).not_valid_after(
                datetime.datetime.utcnow() + datetime.timedelta(days=365)
            ).sign(private_key, hashes.SHA256())
            
            # Write certificate and key
            with open("server.key", "wb") as f:
                f.write(private_key.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.PKCS8,
                    encryption_algorithm=serialization.NoEncryption()
                ))
            
            with open("server.crt", "wb") as f:
                f.write(cert.public_bytes(serialization.Encoding.PEM))
            
            print("SSL certificate generated using cryptography!")
            print("Files created: server.key, server.crt")
            return True
            
        except ImportError:
            print("Cannot generate SSL certificate. Install cryptography:")
            print("   pip install cryptography")
            return False

def create_simple_https_server():
    """Create a simple HTTPS server without external dependencies"""
    try:
        # Generate certificate using ssl module (basic)
        from http.server import HTTPServer, SimpleHTTPRequestHandler
        import socketserver
        
        # Create a simple HTTPS server
        class CustomHTTPServer(HTTPServer):
            def __init__(self, server_address, RequestHandlerClass):
                HTTPServer.__init__(self, server_address, RequestHandlerClass)
                
                # Create SSL context
                self.socket = ssl.wrap_socket(
                    socket.socket(socket.AF_INET, socket.SOCK_STREAM),
                    server_side=True,
                    certfile='server.crt',
                    keyfile='server.key'
                )
                self.server_bind()
                self.server_activate()
        
        print("SSL certificate generated for development")
        print("Open: https://127.0.0.1:5000")
        print("Accept browser security warning")
        
        return True
        
    except Exception as e:
        print(f"Error creating HTTPS server: {e}")
        return False

if __name__ == "__main__":
    print("Generating SSL Certificate for Camera Access")
    print("=" * 50)
    
    if generate_ssl_cert():
        print("\nSSL certificate ready!")
        print("\nUsage:")
        print("1. Run: python app.py")
        print("2. Open: https://127.0.0.1:5000")
        print("3. Accept security warning in browser")
        print("4. Camera access will now work!")
    else:
        print("\nFailed to generate SSL certificate")
        print("\nAlternative Solutions:")
        print("1. Use http://localhost:5000 instead of 127.0.0.1:5000")
        print("2. Upload photos for face verification instead of camera")
        print("3. Install OpenSSL: pip install pyopenssl")
