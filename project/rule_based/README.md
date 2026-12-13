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
1. `python main.py rule --port 8000`
2. `python main.py rule --port 8001`
3. `battlesnake play --name Snake0 --url http://localhost:8000 --name Snake1 --url http://localhost:8001 --width 11 --height 11 --browser`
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
        <td><g><b>The snakes keep walking into the walls.</b></g><br>
        <g><b>FIXED</b> - Changed the wheights so it keeps itself alive now, but I still don't think it's perfect...</g><br>
        They will walk into the walls early for no reason. They could go any way but they pick the walls.<br>
        They do not even need to spawn close to a wall, they just go in that direction.<br>
        They often do it early on, but it can happen at any moment.<br><br>
        <b>This is only and issue when there are more then one snake</b></td>
        <td>The snake knows that the wall will kill it.<br>
        The snake does not confuse itself with the other snake. It knows where on the board it is, it knows that walking into the wall will kill it.</td>
        <td>
        <b>Wheight of getting apples, staying alive and dying</b><br>
        It can get plus points for staying alive, it still kms. It can get 100 points for getting apples and 0.01 for staying alive, it still kms.<br>
        It seems like it has nothing to do with the weight.<br>
        <b>This was the solution, but only when the horizon and iteration is low. When they are not low it will stil kill itself.</b><br><br>
        <b>Horizont and itterations</b><br>
        Different values for the horizont and itterations have been tested. It seems that at some point it go so big that it got worse? But still improving this did not help<br>
        I'm still not sure this is done tho
        </td>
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
