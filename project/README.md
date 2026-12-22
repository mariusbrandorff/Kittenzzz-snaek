# Arguments

`> python main.py <AGENT> [..Options]`  
`string Agent: ['agent', 'rule'], default: 'agent'`

## Agent
### Run (Default)
```text
Arguments:
Options:
	-d --dry			BOOL	Whether to run as dry and export a gif
	-p --port			INT		The port to run the webserver on (default: 8000)
```
### Train
```text
Arguments:
Options:
	-s --steps		INT		How many steps to train for (default: 20000)
```

## Rule based
```text
Arguments:
Options:
	-d --dry			BOOL	Whether to run as dry and export a gif
	-i --iterations	    INT		Iterations? (default: 64)
	-p --port			INT		The port to run the webserver on (default: 8000)
	-v --version		STR		Which version of the rule based agent to run. Chose "mcts" or "soismcts"
```

## Tournament
```text
Arguments:
	tournament		Can only be run in normal games, blackout not implemented
Options:
	--games			INT the amount of games to run
	--max-turns		INT sets the turn limit per game
	--seed			INT sets the seed
	--stochastic	BOOL to switch to agent being stochastic instead of deterministic
	--players		2 or 4, choose between 2 or 4 players (default 4)

```

## To Run Multiplayer Battlesnake
Start multiple snakes on terminals with each their port:
`> python main.py <AGENT> --port <PORT>`  

Open new terminal and execute command with each snake's URL

```text
battlesnake play --name Snake1 --url http://localhost:<PORT> --name Snake2 --url http://localhost:<PORT> --name Snake3 --url http://localhost:<PORT> --width 11 --height 11 --browser
```
