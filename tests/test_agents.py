import pytest
from src.coordinator import Coordinator

@pytest.fixture
def coord():
    return Coordinator()

def test_simple_query(coord):
    response = coord.handle_query("What are the main types of neural networks?")
    assert "CNN" in response  # From mock

# Add more for other scenarios...