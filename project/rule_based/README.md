<style>
r { color: Red }
o { color: Orange }
g { color: Green }
bl { color: Blue }
pu { color: Purple }
</style>

These are notes regarding the rulebased agent, I want to collect it all in one place cuz I need to write all my thoughts down.<br>
<r>**We will delete this file at some point.**</r>
<hr>

#### For testing
So yeah I know this, but I'll just write it here so I can copy it<br>
Open three terminal at once.<br>
In all of them `cd project`<br>
Run these comands in the different terminals:
1.
```
python main.py rule --port 8000
```
2.
```
python main.py rule --port 8001
```
3.
```
battlesnake play --name Snake0 --url http://localhost:8000 --name Snake1 --url http://localhost:8001 --width 11 --height 11 --browser
```
<hr>

# Notes
### What works<br>
- Single snake works fine
  - Because we remove all paths that can kill you to avoid spending time examining "dead" paths the snake is not the perfect snake, however this improves multi-snake plays <pu>_(Maybe this should be improved)_</pu>
- We can have more than one snake
  - The snakes run on different ports
  - The snakes examin their own moves not the other snakes move
  - <pu>The snakes asume that the other snakes will move up _(This should be improved)_</pu>
- MCTS should work

### What does not work<br>
<table>
    <tr>
        <th>Topic</th>
        <th>What does work</th>
        <th>What we have tried</th>
    </tr>
    <tr>
        <td><r><b>Sometimes the snakes don't do the move they pick</b></r><br>
        This is only and issue when there's a high horizon and/or high iteration. Then it will pick eg. left but go up, and I think that's why it kills itself.</td>
        <td>So the mcts does still work becuase it picks the right option, but the snake goes up.<br>
        Up the the default option when there is no other move.</td>
        <td>Could it be that the reasoning takes too long? And then it just does something?<br>
        It's just a thought. I'm really not sure.</td>
    </tr>
    <tr>
        <td><r><b>The horizont.</b></r><br>
        I've just got a hunch that this is not perfect but idk.</td>
        <td>Technically it works, but we have done nothing for optimizing it/testing it, exept trying different things</td>
        <td>I just don't belive it's the most optimal.</td>
    </tr>
    <tr>
        <td><b>The snakes are not murderus.</b><br>
        They don't try to kill the other snake, they just try to avoid them.</td>
        <td>This has just not been implemented yet. It's probably not important, but it would be cool.</td>
        <td></td>
    </tr>
<table>


### What needs improvement<br>
- The snakes assumptions about the other snake. This is like not good enough I would say.
- Right now the snake does not look into a path where it dies. Meaning when something is an illegal move it will just drop that path and never consider it. This way the agent can go deeper in other paths.<br>This is really good, right, it doesn't sound like an issue, well this is the thing: the agent can not do mcts when there are no legal moves (this will crash the system) so if there is no legal moves "up" will be considered legal.<br>This makes the agent pick "up" a lot more and does decrease the quality of it.<br>This is clear when playihng single-snake. This might be an issue, it's deffinetly a trade off from getting the bigger depth.
- Partially oberservable **Information Set MCTS**
