import requests

url = "http://localhost:8000/v1/score"

payload = {
    "request": {
        "transaction_id": "123e4567-e89b-12d3-a456-426614174000",
        "user_id": "user-123",
        "device_id": "device-abc",
        "ip_address": "192.168.1.1",
        "merchant_id": "merchant-456",
        "amount": 99.99,
        "timestamp_utc": 1690123456.789,
        "currency": "USD",
        "payment_method": "credit_card"
    },  # ← REQUIRED comma here

    "auth_token": {
        "user_id": "string",
        "roles": ["string"],
        "expires": 0,
        "token_type": "string"
    }
}

response = requests.post(url, json=payload)

print("Status code:", response.status_code)
print("Response JSON:", response.json())