import os
import requests
import json
from io import BytesIO
from PIL import Image
import base64

# --- 設定 ---
# LOVOTカメラのローカルURL
CAMERA_URL = "https://DN1014TS46D4R7FI11C9.local:8888/cam/omni?device_id=DL1002M1GIJ6FPWZ15K0&width=720"
# 画像ダウンロード時の潜在的な証明書エラーを無視
VERIFY_SSL = False

# --- Gemini REST API設定 ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
API_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
PROMPT = "この画像はオフィスや研究室にいるLOVOTが天球カメラで撮影したものです．画像にうつっている人の表情や様子，雰囲気について日本語で詳細に説明し、オフィスの管理者が雰囲気の特定や改善ができるように分析してください．"

# --- メイン処理 ---
def analyze_lovot_camera():
    if not GEMINI_API_KEY:
        print("\n[❌ APIキーエラー] 環境変数 GEMINI_API_KEY が設定されているか確認してください。")
        return

    print("1. カメラURLから画像をダウンロード中...")

    # 1. 画像のダウンロード
    try:
        response = requests.get(CAMERA_URL, verify=VERIFY_SSL)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"\n[❌ 画像取得エラー] アクセスに失敗しました。詳細: {e}")
        return

    # 2. 画像データをメモリ上でPIL Imageオブジェクトに変換し、Base64にエンコード
    image_data = BytesIO(response.content)
    try:
        img = Image.open(image_data)
        
        # PIL ImageをBase64文字列に変換（REST APIで画像を送信する標準的な方法）
        buffer = BytesIO()
        img.save(buffer, format="JPEG")  # LOVOTカメラの出力形式に合わせる
        encoded_image = base64.b64encode(buffer.getvalue()).decode('utf-8')
        mime_type = "image/jpeg"

    except Exception as e:
        print(f"\n[❌ 画像形式エラー] ダウンロードしたデータが有効な画像ファイルではありませんでした。詳細: {e}")
        return

    print("2. Gemini REST APIを使用して画像を分析中... (数秒かかる場合があります)")
    
    # 3. Gemini REST API呼び出し用のペイロード構築
    headers = {
        "Content-Type": "application/json"
    }

    payload = {
        "contents": [
            {
                "parts": [
                    # Base64エンコードされた画像データ
                    {"inlineData": {"data": encoded_image, "mimeType": mime_type}},
                    # プロンプト（テキスト）
                    {"text": PROMPT}
                ]
            }
        ]
    }
    
    # 4. API呼び出し
    try:
        api_response = requests.post(
            f"{API_ENDPOINT}?key={GEMINI_API_KEY}",
            headers=headers,
            data=json.dumps(payload)
        )
        api_response.raise_for_status() 
        
        response_json = api_response.json()
        
        # 5. 結果の表示
        gemini_response = response_json['candidates'][0]['content']['parts'][0]['text']

        print("\n" + "="*40)
        print("✅ Geminiによる状況分析 (結果)")
        print("="*40)
        print(gemini_response)
        print("="*40)

    except requests.exceptions.RequestException as e:
        print(f"\n[❌ Gemini API通信エラー] API呼び出し中にエラーが発生しました。詳細: {e}")
    except (KeyError, IndexError):
        print("\n[❌ API応答エラー] API応答のパースに失敗しました。")
        print(f"完全な応答: {api_response.text}")
    except Exception as e:
        print(f"\n[❌ 予期せぬエラー] 詳細: {e}")

if __name__ == "__main__":
    analyze_lovot_camera()
