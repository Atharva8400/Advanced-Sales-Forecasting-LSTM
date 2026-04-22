import requests
import json

def test_prediction_endpoint():
    url = "http://127.0.0.1:8000/predict"
    # Sample data: 7 days of sales
    payload = {
        "last_7_days": [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0]
    }
    
    response = requests.post(url, json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert "forecast" in data
    print(f"✅ API Test Passed! Forecast: {data['forecast']}")

def test_invalid_input():
    url = "http://127.0.0.1:8000/predict"
    # Sending only 3 days instead of 7
    payload = {"last_7_days": [100, 110, 120]}
    
    response = requests.post(url, json=payload)
    # Should fail with 400 or 500 error
    assert response.status_code != 200
    print("✅ Error Handling Test Passed! (System correctly rejected invalid data)")

if __name__ == "__main__":
    # Ensure your uvicorn server is running before executing this
    try:
        test_prediction_endpoint()
        test_invalid_input()
    except Exception as e:
        print(f"❌ Test Failed: {e}")