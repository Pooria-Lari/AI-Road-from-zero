import math

# memory
history = []
memory = 0

while True:
    print("\n===== ماشین حساب =====")
    print("1) جمع")
    print("2) تفریق")
    print("3) ضرب")
    print("4) تقسیم")
    print("5) توان")
    print("6) جذر")
    print("7) فاکتوریل")
    print("8) سینوس")
    print("9) کسینوس")
    print("10) لگاریتم طبیعی")
    print("11) میانگین")
    print("12) نمایش تاریخچه")
    print("13) ذخیره در حافظه")
    print("14) نمایش حافظه")
    print("0) خروج")

    choice = input("انتخاب: ")

    if choice == "0":
        print("خداحافظ!")
        break

    elif choice == "1":
        a = float(input("عدد اول: "))
        b = float(input("عدد دوم: "))
        result = a + b
        print("نتیجه:", result)
        history.append(f"{a} + {b} = {result}")

    elif choice == "2":
        a = float(input("عدد اول: "))
        b = float(input("عدد دوم: "))
        result = a - b
        print("نتیجه:", result)
        history.append(f"{a} - {b} = {result}")

    elif choice == "3":
        a = float(input("عدد اول: "))
        b = float(input("عدد دوم: "))
        result = a * b
        print("نتیجه:", result)
        history.append(f"{a} * {b} = {result}")

    elif choice == "4":
        a = float(input("عدد اول: "))
        b = float(input("عدد دوم: "))
        if b == 0:
            print("خطا: تقسیم بر صفر مجاز نیست!")
        else:
            result = a / b
            print("نتیجه:", result)
            history.append(f"{a} / {b} = {result}")

    elif choice == "5":
        a = float(input("پایه: "))
        b = float(input("توان: "))
        result = a ** b
        print("نتیجه:", result)
        history.append(f"{a} ^ {b} = {result}")

    elif choice == "6":
        a = float(input("عدد: "))
        if a < 0:
            print("خطا: جذر عدد منفی تعریف نشده!")
        else:
            result = math.sqrt(a)
            print("نتیجه:", result)
            history.append(f"sqrt({a}) = {result}")

    elif choice == "7":
        n = int(input("عدد صحیح: "))
        if n < 0:
            print("خطا: فاکتوریل برای اعداد منفی تعریف نشده!")
        else:
            result = 1
            for i in range(1, n + 1):
                result = result * i
            print("نتیجه:", result)
            history.append(f"{n}! = {result}")

    elif choice == "8":
        a = float(input("زاویه (رادیان): "))
        result = math.sin(a)
        print("نتیجه:", result)
        history.append(f"sin({a}) = {result}")

    elif choice == "9":
        a = float(input("زاویه (رادیان): "))
        result = math.cos(a)
        print("نتیجه:", result)
        history.append(f"cos({a}) = {result}")

    elif choice == "10":
        a = float(input("عدد: "))
        if a <= 0:
            print("خطا: لگاریتم فقط برای اعداد مثبت است!")
        else:
            result = math.log(a)
            print("نتیجه:", result)
            history.append(f"ln({a}) = {result}")

    elif choice == "11":
        n = int(input("چند عدد؟ "))
        total = 0
        for i in range(n):
            x = float(input(f"عدد {i+1}: "))
            total = total + x
        if n > 0:
            result = total / n
            print("میانگین:", result)
            history.append(f"mean = {result}")
        else:
            print("خطا: تعداد باید بیشتر از صفر باشد!")

    elif choice == "12":
        if len(history) == 0:
            print("تاریخچه خالی است.")
        else:
            for i in range(len(history)):
                print(i + 1, ")", history[i])

    elif choice == "13":
        memory = float(input("مقدار برای ذخیره: "))
        print("در حافظه ذخیره شد.")

    elif choice == "14":
        print("حافظه:", memory)

    else:
        print("گزینه نامعتبر!")