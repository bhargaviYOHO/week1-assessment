import csv
import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


def main():
    # 1. Load environment variables from .env
    load_dotenv()
    api_key = os.getenv("API_KEY")
    headers = {"X-API-Key": api_key} if api_key else {}

    # 2. Read data/employees.csv with csv.DictReader
    csv_path = Path("data/employees.csv")
    with open(csv_path, mode="r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    employees = [
        {
            "id": int(row["id"]),
            "name": row["name"],
            "department": row["department"],
            "salary": int(row["salary"]),
            "city": row["city"],
        }
        for row in rows
    ]

    # Write data/employees.json
    with open("data/employees.json", mode="w", encoding="utf-8") as jf:
        json.dump(employees, jf, indent=2)

    # Filter high earners (salary > 50000) and write data/high_earners.csv
    high_earners = [emp for emp in employees if emp["salary"] > 50000]
    with open("data/high_earners.csv", mode="w", encoding="utf-8", newline="") as hf:
        writer = csv.DictWriter(hf, fieldnames=["id", "name", "department", "salary", "city"])
        writer.writeheader()
        writer.writerows(high_earners)

    print(f"Rows read: {len(employees)} | High earners: {len(high_earners)}")

    # 3. GET users API with timeout=5 and error handling
    base_url = "https://jsonplaceholder.typicode.com"
    try:
        response = requests.get(f"{base_url}/users", headers=headers, timeout=5)
        response.raise_for_status()
        users_data = response.json()

        parsed_users = []
        for user in users_data:
            company = user.get("company") or {}
            address = user.get("address") or {}
            parsed_users.append(
                {
                    "id": user.get("id"),
                    "name": user.get("name"),
                    "email": user.get("email"),
                    "city": address.get("city"),
                    "company_name": company.get("name"),
                }
            )

        for u in parsed_users[:3]:
            print(f"{u['id']} - {u['name']} - {u['email']}")

        with open("data/users.json", mode="w", encoding="utf-8") as uf:
            json.dump(parsed_users, uf, indent=2)

    except requests.Timeout:
        print("Request timed out.")
    except requests.ConnectionError:
        print("Connection error occurred.")
    except requests.HTTPError as err:
        print(f"HTTP error: {err}")

    # Check /users/9999 for 404
    try:
        not_found_resp = requests.get(f"{base_url}/users/9999", headers=headers, timeout=5)
        if not_found_resp.status_code == 404:
            print("/users/9999 -> 404 Not found")
        else:
            not_found_resp.raise_for_status()
    except requests.Timeout:
        print("/users/9999 -> Timeout")
    except requests.ConnectionError:
        print("/users/9999 -> ConnectionError")


if __name__ == "__main__":
    main()