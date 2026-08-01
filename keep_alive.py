from selenium import webdriver
from selenium.webdriver.chrome.options import Options
import time

APP_URL = "https://diacheck-ai-for-diabetes.streamlit.app/"

def keep_app_awake():
    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1280,800")

    driver = webdriver.Chrome(options=options)
    try:
        print(f"Visiting {APP_URL} ...")
        driver.get(APP_URL)

        # Give the app time to fully load and open its WebSocket connection
        time.sleep(15)

        # If the app is asleep, Streamlit shows a "wake up" button - try to click it
        try:
            wake_button = driver.find_element(
                "xpath", "//button[contains(., 'get this app back up')]"
            )
            wake_button.click()
            print("App was asleep - clicked the wake-up button.")
            time.sleep(20)
        except Exception:
            print("App was already awake, no wake-up button found.")

        print("Done. App should now be awake / active.")
    finally:
        driver.quit()

if __name__ == "__main__":
    keep_app_awake()
