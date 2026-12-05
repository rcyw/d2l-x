def main():
    """
    Main function of the application
    """
    print("Hello from Python DevContainer!")

    # Example of using a library that would be installed via requirements.txt
    try:
        import requests
        response = requests.get("https://api.github.com")
        print(f"GitHub API Status: {response.status_code}")
    except ImportError:
        print("Requests library not installed. Run 'setup-python-env.sh' to install dependencies.")


if __name__ == "__main__":
    main()
