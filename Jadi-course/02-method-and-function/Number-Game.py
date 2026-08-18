from random import randint

def welcome():
    print("Welcome to Number Game")


def win(comNum,guss):
    return comNum == guss


def answer(comNum,guss):
    if comNum > guss:
        return "num is larger"
    elif comNum < guss:
        return "num is smaller"
    return "num is equal"


def get_guss():
    return int(input("enter comNum \n"))


def finish(x):
    if x.upper() == "Y":
        return True


welcome()
continue_the_game = True
while continue_the_game:
    comNum = randint(1,21)
    print(comNum)
    guss = None

    while(not win(comNum,guss)):
        guss = get_guss()
        print(answer(comNum,guss))
        win(comNum,guss)
    continue_the_game = finish(input("continue ? Y\n"))