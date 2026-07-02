import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


def download_from_oss(bucket_name, object_key, access_key_id, access_key_secret):
    try:
        import oss2
        auth = oss2.Auth(access_key_id, access_key_secret)
        bucket = oss2.Bucket(auth, f"https://{bucket_name}.oss-cn-hangzhou.aliyuncs.com", bucket_name)
        
        local_path = DATA_DIR / "trading.db"
        print(f"Downloading from OSS: {object_key} -> {local_path}")
        
        def progress_callback(bytes_consumed, total_bytes):
            if total_bytes > 0:
                percent = (bytes_consumed / total_bytes) * 100
                sys.stdout.write(f"\rProgress: {percent:.2f}% ({bytes_consumed}/{total_bytes})")
                sys.stdout.flush()
        
        bucket.get_object_to_file(object_key, str(local_path), progress_callback=progress_callback)
        print("\nDownload completed!")
        return True
    except Exception as e:
        print(f"OSS download failed: {e}")
        return False


def download_from_cos(bucket_name, object_key, secret_id, secret_key):
    try:
        from qcloud_cos import CosConfig, CosS3Client
        config = CosConfig(Region='ap-guangzhou', SecretId=secret_id, SecretKey=secret_key)
        client = CosS3Client(config)
        
        local_path = DATA_DIR / "trading.db"
        print(f"Downloading from COS: {object_key} -> {local_path}")
        
        response = client.get_object(Bucket=bucket_name, Key=object_key)
        with open(local_path, 'wb') as f:
            f.write(response['Body'].read())
        print("Download completed!")
        return True
    except Exception as e:
        print(f"COS download failed: {e}")
        return False


def download_from_url(url):
    try:
        import requests
        local_path = DATA_DIR / "trading.db"
        print(f"Downloading from URL: {url} -> {local_path}")
        
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(local_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        sys.stdout.write(f"\rProgress: {percent:.2f}% ({downloaded}/{total_size})")
                        sys.stdout.flush()
        
        print("\nDownload completed!")
        return True
    except Exception as e:
        print(f"URL download failed: {e}")
        return False


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Download trading database")
    parser.add_argument('--oss', action='store_true', help='Download from Aliyun OSS')
    parser.add_argument('--cos', action='store_true', help='Download from Tencent COS')
    parser.add_argument('--url', type=str, help='Download from direct URL')
    parser.add_argument('--bucket', type=str, help='Bucket name')
    parser.add_argument('--key', type=str, help='Object key/path')
    parser.add_argument('--id', type=str, help='Access key ID / Secret ID')
    parser.add_argument('--secret', type=str, help='Access key secret / Secret key')
    
    args = parser.parse_args()
    
    if args.oss:
        if not all([args.bucket, args.key, args.id, args.secret]):
            print("Error: --oss requires --bucket, --key, --id, --secret")
            return
        download_from_oss(args.bucket, args.key, args.id, args.secret)
    
    elif args.cos:
        if not all([args.bucket, args.key, args.id, args.secret]):
            print("Error: --cos requires --bucket, --key, --id, --secret")
            return
        download_from_cos(args.bucket, args.key, args.id, args.secret)
    
    elif args.url:
        download_from_url(args.url)
    
    else:
        print("Usage:")
        print("  python download_data.py --oss --bucket mybucket --key trading.db --id AKxxx --secret xxx")
        print("  python download_data.py --cos --bucket mybucket --key trading.db --id AKxxx --secret xxx")
        print("  python download_data.py --url https://example.com/trading.db")


if __name__ == "__main__":
    main()