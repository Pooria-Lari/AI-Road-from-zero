#from random import choice --- later
from AIPlayer import AIPlayer


def show(board):
    print("------------------------------------------------")
    print(f"{board[0]} | {board[1]} | {board[2]}")
    print("--+---+--")
    print(f"{board[3]} | {board[4]} | {board[5]}")
    print("--+---+--")
    print(f"{board[6]} | {board[7]} | {board[8]}")
    print("------------------------------------------------\n\n")


def check_win(board, player):
    wins = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6)
    ]

    for a, b, c in wins:
        if board[a] == board[b] == board[c] == player:
            return True
    return False


def get_move(board):
    while True:
        try:
            player_input = int(input("enter your move: \n"))
        except ValueError:
            print("Enter number")
            continue
        if 1 <= player_input <= 9:
            if board[player_input-1] == " ":
                return player_input-1
            else:
                print("is not empty!")
        else:
            print("out of range!")

def is_full(board):
    for _ in board:
        if _ == " ":
            return False
    return True


def switch(p):
    return "O" if p == "X" else "X"


def main():
    board = [" "] * 9
    Player = 'X'
    nobat = Player
    cpu_player = AIPlayer(symbol_self="O",symbol_player="X")


    while True:
        show(board)

        if nobat == Player:
            index = get_move(board)
            board[index] = nobat
        else:
            index = cpu_player.choose_move(board)
            board[index] = nobat


        if check_win(board, nobat):
            show(board)
            print(f"{nobat} wins!")
            break


        if is_full(board):
            show(board)
            print("مساوی!")
            break

        nobat = switch(nobat)

main()


