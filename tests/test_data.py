from io import BytesIO
from unittest.mock import Mock

from train import read_s3_csv


def test_read_s3_csv(monkeypatch):
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://example.com")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test_key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test_secret")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ru-central1")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test.csv")

    csv_data = b"listing_id,price\n001,100.0\n002,200.0\n"

    mock_s3 = Mock()
    mock_s3.get_object.return_value = {
        "Body": BytesIO(csv_data)
    }

    monkeypatch.setattr(
        "train.boto3.client",
        Mock(return_value=mock_s3)
    )

    result = read_s3_csv()

    assert result.shape == (2, 2)
    assert result["listing_id"].tolist() == ["001", "002"]
    assert result["price"].tolist() == [100.0, 200.0]

    mock_s3.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="test.csv"
    )