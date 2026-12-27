"""Writes english2.txt: sentences that are dense in the sounds that Ukrainian lacks. Every one is different; run again for the same file."""
import itertools, random
from pathlib import Path
R = random.Random(7)
OWN = """The sheep on the ship were fast asleep.
Fill the bowl, but do not feel bad if it is full.
The fool filled the pool, and the pool was full.
He pulled the wool over her eyes.
Look at Luke, he took a loop around the lake.
Did he sit in that seat, or did he slip and sleep?
Live here if you want, but leave before winter.
The bitter beater was beaten by a bit of butter.
His hat had a hole, and his heart had one too.
Hurry home, Henry, the hall is horribly hot.
Who heard him whistle behind the hedge?
Here is half a handful of hazelnuts.
We went west while the weather was warm.
What would we want with a wooden wagon?
One wise woman wanders in the woods every Wednesday.
Will you wait while I wash the window?
The wolf would not walk through the wet wool.
I think these three things are worth the wait.
Neither of them bothered to breathe.
The thunder thickened over the northern path.
This is the father of the other brother.
Thursday is the birthday of both my brothers.
They thanked them for the thoughtful wreath.
With the cloth on the earth, the bath felt smooth.
Nothing is worth more than the truth, though it may be thin.
The red river runs rapidly round the rocks.
Rory rarely remembers where the ring rolled.
A rare red rose grew near the railroad track.
Bring the brown bread and a very ripe pear.
The cat sat on a black mat and had a snack.
Pack the bag, Sam, the van is at the back.
Dad had a bad plan and an even worse map.
That man ran after a taxi with a lamp in his hand.
Such a lovely summer, and nothing but dust and mud.
My cousin loves honey, nuts and other sweet stuff.
Some of us must come up with enough money.
The young duck stumbled under the bus.
The nurse heard the bird before the third verse.
Her first word was the worst I had ever heard.
Early birds turn the dirt and search for worms.
The girl in the purple shirt works at the church.
About a dozen bananas were given to the captain.
The sofa and the camera belong to Amanda.
A banana, a panda and an umbrella, what a collection.
Ken can pen a letter, but the pan is in the den.
The men sent ten red pens to the man in the tent.
The dog walked along the long lawn and yawned.
All small balls fall off the tall wall.
I saw the daughter who bought the coffee.
Go slowly, the road is cold and the boat is old.
No one knows whose phone was thrown in the snow.
Joe wrote a note and told nobody.
They say the train may be delayed again today.
Kate made a cake and gave it to Jane.
I might try to find the right light tonight.
My wife tried five kinds of white wine.
Our house is now without a sound and without a mouse.
The loud crowd found its way out of town.
Boys make noise when they destroy their toys.
The oil was boiling, and the coin was spoiled.
Roy pointed at the soil and avoided my voice.
Measure twice and cut once, as usual.
Her vision of leisure is a garage full of treasure.
It was a pleasure to watch television in beige pajamas.
Judge Jones just joined the large orange jury.
George changed the page and enjoyed the magic.
Which child chose the cheap chair in the kitchen?
Charles reached for the cheese and touched the chocolate.
She should wash the dishes and shut the shop.
Sure, the ocean shines, but the shore is sharp.
The singer was bringing strong young men along.
Hang the long string on the wrong ring.
The very vivid view of the valley was never overvalued.
We value very fresh vegetables, vinegar and velvet.
Vera wore a vest, while Wendy was in the west.
Vincent went to Wales in a white van.
Little battles are better than a bitter letter.
Put the butter and the water in a bigger bottle.
A lot of it is better left for later.
The ladder was lighter than the matter in the attic.
People usually pull the middle handle.
The little apple fell into the simple bottle.
Tell Bill the bell still fell on the hill.
Cool milk, cold salt and a couple of pickles.
You used to use a huge yellow umbrella.
A few new students refused to argue in the queue.
Beautiful music is a human value.
The poor tourist was sure of the cure.
Peter kept ten tiny cups of tea on top.
Take two tablets and talk to Tom tomorrow.
Kids can cook a cake quite quickly.
The curious squirrel squeezed a square walnut.
Three free throws, then through the throne room.
I threw three thick threads through the thimble.
Is it easy to see the difference between his and he is?
The eagle eats either eels or beans.
It is a big mistake to mix milk with this drink.
She sees cheap jeans in each of these stores.
Would you put a good book under your foot?
The moon is blue, and so is the new roof.
Hugo has a huge house on a high hill.
Perhaps her husband hid behind the old hotel.
How happy he had been, and how he hated to go.
The author thought the other word was rather rough.
Were they worried about where we were?
Walter was wearing worn leather and a warm sweater.""".splitlines()
WHO = ["my mother", "the other brother", "her older sister", "the third worker", "that girl", "the weather man", "a hungry squirrel", "the young lawyer",
       "every teacher", "their neighbor", "the quiet woman", "his uncle", "the old author", "a thirsty runner", "our manager", "the whole team", "somebody"]
DID = ["carried", "washed", "threw away", "wanted", "heard about", "rather liked", "walked past", "wrapped up", "brought back", "thought about", "looked at", "worried about", "searched for", "gathered", "remembered"]
WHAT = ["the warm bread", "three thin wires", "the wooden wheel", "a dirty shirt", "the heavy hammer", "that black hat", "a cup of water", "the yellow leather jacket", "the first word",
        "another rusty anchor", "a bunch of flowers", "the broken mirror", "both of the bathrooms", "a very good book", "the hidden path", "an awful sandwich", "the south wall"]
WHEN = ["on Thursday", "with great care", "before the winter", "after a while", "in the middle of the month", "without a word", "rather early", "for the third time",
        "under the bridge", "in the other room", "just now", "at the worst moment", "because of the weather", "as usual", "during the thunderstorm"]
ASK = ["Where would", "Why should", "How could", "When will"]
DO = ["carry", "wash", "throw away", "wrap up", "bring back", "think about", "look at", "worry about", "search for", "gather", "remember"]
def deck(items, n):
    out = []
    while len(out) < n:
        out += R.sample(items, len(items))
    return out[:n]
lines = list(OWN)
for a, b, c, d in zip(deck(WHO, 300), deck(DID, 300), deck(WHAT, 300), deck(WHEN, 300)):
    lines.append(f"{a[0].upper() + a[1:]} {b} {c} {d}.")
for q, a, b, c in zip(deck(ASK, 80), deck(WHO, 80), deck(DO, 80), deck(WHAT, 80)):
    lines.append(f"{q} {a} {b} {c}?")
for a, b, c, x, y in zip(deck(WHO, 100), deck(DID, 100), deck(WHAT, 100), deck(WHO, 100), deck(WHAT, 100)):
    if a != x and c != y:
        lines.append(f"{a[0].upper() + a[1:]} {b} {c}, but {x} never saw {y}.")
old = set(Path(__file__).with_name("english.txt").read_text(encoding="utf-8").splitlines())
lines = [l for l in dict.fromkeys(lines) if l not in old]
Path(__file__).with_name("english2.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(len(lines))
