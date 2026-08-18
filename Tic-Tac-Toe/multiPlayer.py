def show(board):
    print(f"{board[0]} | {board[1]} | {board[2]}")
    print("--+---+--")
    print(f"{board[3]} | {board[4]} | {board[5]}")
    print("--+---+--")
    print(f"{board[6]} | {board[7]} | {board[8]}")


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
            player_input = int(input())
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
    player = "X"

    while True:
        show(board)

        # ۱. حرکت
        index = get_move(board)
        board[index] = player

        # ۲. چک برد
        if check_win(board, player):
            show(board)
            print(f"{player} wins!")
            break

        # ۳. چک مساوی
        if is_full(board):
            show(board)
            print("مساوی!")
            break

        # ۴. تعویض نوبت
        player = switch(player)

main()

def inteligent(board):
    for index in range(9):
        if board[index] == " ":
            i.append(index)

