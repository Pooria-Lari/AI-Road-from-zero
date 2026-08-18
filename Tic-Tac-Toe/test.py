def show(board):
    print(f"{board[0]} | {board[1]} | {board[2]}")
    print("--+---+--")
    print(f"{board[3]} | {board[4]} | {board[5]}")
    print("--+---+--")
    print(f"{board[6]} | {board[7]} | {board[8]}")
    print()

def get_move(board, player):
    while True:
        try:
            move = int(input(f"بازیکن {player}، خانه (۱-۹): "))
            if not 1 <= move <= 9:
                print("عدد بین ۱ تا ۹ وارد کن")
                continue
            index = move - 1
            if board[index] != " ":
                print("این خانه پر است")
                continue
            return index
        except ValueError:
            print("لطفاً یک عدد وارد کن")

def check_win(board, player):
    wins = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
    return any(board[a] == board[b] == board[c] == player for a,b,c in wins)

def play():
    board = [" "] * 9
    player = "X"
    while True:
        show(board)
        index = get_move(board, player)
        board[index] = player

        if check_win(board, player):
            show(board)
            print(f"🎉 بازیکن {player} برد!")
            break
        if " " not in board:
            show(board)
            print("مساوی!")
            break
        player = "O" if player == "X" else "X"

play()