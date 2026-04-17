import requests

# Token and API Base URL
ACCESS_TOKEN = "1a96ccfb879cc40317c31a377da284acf0dce4fe1be7388c4a0f8e178d1cb2de"
API_BASE_URL = "https://api.webflow.com"
HEADERS = {
    "Authorization": f"Bearer {ACCESS_TOKEN}",
    "accept-version": "1.0.0"  # Webflow API version
}

# Step 1: Get Site Details
def get_site_details():
    response = requests.get(f"{API_BASE_URL}/sites", headers=HEADERS)
    if response.status_code == 200:
        sites = response.json()
        for site in sites:
            print(f"Site Name: {site['name']}")
            print(f"Site ID: {site['_id']}")
            print(f"Site Domains: {site['domains']}")
    else:
        print(f"Failed to retrieve site details: {response.status_code}")
        print(response.text)

# Step 2: Get Collections for a Site
def get_collections(site_id):
    response = requests.get(f"{API_BASE_URL}/sites/{site_id}/collections", headers=HEADERS)
    if response.status_code == 200:
        collections = response.json()
        for collection in collections:
            print(f"Collection Name: {collection['name']}")
            print(f"Collection ID: {collection['_id']}")
    else:
        print(f"Failed to retrieve collections: {response.status_code}")
        print(response.text)

# Step 3: Add Content to a Collection
def add_collection_item(collection_id, fields):
    # Ensure the fields match your Webflow collection's schema
    payload = {"fields": fields}
    response = requests.post(
        f"{API_BASE_URL}/collections/{collection_id}/items",
        headers=HEADERS,
        json=payload
    )
    if response.status_code == 200:
        print("Item added successfully:")
        print(response.json())
    else:
        print(f"Failed to add item: {response.status_code}")
        print(response.text)

# Example Usage
if __name__ == "__main__":
    # Get site details
    get_site_details()

    # Replace with your site's ID (retrieved from get_site_details)
    SITE_ID = "your_site_id_here"

    # Get collections for the site
    get_collections(SITE_ID)

    # Replace with your collection's ID and fields
    COLLECTION_ID = "your_collection_id_here"
    FIELDS = {
        "name": "Test Item",
        "_archived": False,
        "_draft": False
        # Add other fields as per your collection schema
    }
    add_collection_item(COLLECTION_ID, FIELDS)