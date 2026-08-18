from random import randint

def welcome():
    print("🎮 Welcome to Number Game")

def win(com_num, guess):
    return com_num == guess

def hint(com_num, guess):
    if com_num > guess:
        return "عدد بزرگ‌تر است ⬆️"
    elif com_num < guess:
        return "عدد کوچک‌تر است ⬇️"
    return "برابر است"

def get_guess():
    while True:
        try:
            return int(input("حدس بزن (۱ تا ۲۰): "))
        except ValueError:
            print("لطفاً یک عدد وارد کن.")

def wants_to_continue():
    return input("ادامه؟ (Y/n): ").strip().upper() == "Y"

# --- بازی ---
welcome()
playing = True

while playing:
    com_num = randint(1, 20)
    attempts = 0

    while True:
        guess = get_guess()
        attempts += 1

        if win(com_num, guess):
            print(f"🎉 بردی! در {attempts} حدس.")
            break

        print(hint(com_num, guess))

    playing = wants_to_continue()