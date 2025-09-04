from enum import Enum


class MapItem(int, Enum):
	UNKNOWN = 1
	NONE = 2
	LEFT = 3
	UP = 4
	RIGHT = 5
	DOWN = 6
	OBSTACLE = 7
	COIN = 8


class MoveDir(int, Enum):
	LEFT = 3
	UP = 4
	RIGHT = 5
	DOWN = 6


assert MoveDir.LEFT == MapItem.LEFT
assert MoveDir.RIGHT == MapItem.RIGHT
assert MoveDir.UP == MapItem.UP
assert MoveDir.DOWN == MapItem.DOWN
