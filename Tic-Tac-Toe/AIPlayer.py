from random import choice


class AIPlayer():

    LINES = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6),
    ]

    def __init__(self, symbol_self="O", symbol_player="X"):
        self.symbol_self = symbol_self
        self.symbol_player = symbol_player

    def choose_move(self, board):
        strategies = [
            self.win_move,
            self.block_move,
            self.center_move,
            self.corner_move,
            self.any_move,
        ]
        for strategy in strategies:
            move = strategy(board)
            if move is not None:
                return move

    def empty_cells(self, board):
        empty_cells_list = []
        for i in range(len(board)):
            if board[i] == ' ':
                empty_cells_list.append(i)
        return empty_cells_list

    def find_threats(self, board, symbol):
        result = []
        for lines in self.LINES:
            vals = []
            for i in lines:
                vals.append(board[i])
            if vals.count(symbol) == 2 and vals.count(' ') == 1:
                empty_idx = lines[vals.index(" ")]
                result.append(empty_idx)
        return result


    def win_move(self, board):
        _index = self.find_threats(board, self.symbol_self)
        #if len(_index) > 0:
        if _index:
            return _index[0]


    def block_move(self, board):
        _index = self.find_threats(board, self.symbol_player)
        #if len(_index) > 0:
        if _index:
            return _index[0]

    def center_move(self, board):
        empty_idx = self.empty_cells(board)
        if 4 in empty_idx:
            return 4

    def corner_move(self, board):
        empty_idx = self.empty_cells(board)
        counter = []
        for i in (0, 2, 6, 8):
            if i in empty_idx:
                counter.append(i)
        if counter:
            return choice(counter)
        return None


    def any_move(self, board):
        empty_idx = self.empty_cells(board)
        counter = []
        for i in empty_idx:
            counter.append(i)
        if counter:
            return choice(counter)
        return None
