// Notes prints how a text is read, for the training and for checks.
//
//	notes cs|en < lines.txt   a JSON object for every line: symbols and stress, or null
//	notes inventory           the new symbols and the Ukrainian ones they start from
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"log"
	"os"

	"liltts/lang"
)

func main() {
	log.SetFlags(0)
	out := json.NewEncoder(os.Stdout)
	out.SetEscapeHTML(false)
	if len(os.Args) != 2 {
		log.Fatal("usage: notes cs|en|inventory")
	}
	switch os.Args[1] {
	case "inventory":
		var all [][2]string
		for _, s := range append(lang.CzechSounds, lang.EnglishSounds...) {
			all = append(all, [2]string{s.Symbol, s.Near})
		}
		out.Encode(all)
	case "cs", "en":
		read := lang.Czech
		if os.Args[1] == "en" {
			read = lang.English
		}
		in := bufio.NewScanner(os.Stdin)
		in.Buffer(nil, 1<<20)
		for in.Scan() {
			notes := read(in.Text())
			if notes == nil {
				fmt.Println("null")
				continue
			}
			var r struct {
				Symbols []string `json:"symbols"`
				Stress  []int    `json:"stress"`
			}
			for _, n := range notes {
				r.Symbols, r.Stress = append(r.Symbols, n.Symbol), append(r.Stress, n.Stress)
			}
			out.Encode(r)
		}
		if err := in.Err(); err != nil {
			log.Fatal(err)
		}
	default:
		log.Fatalf("unknown language %q", os.Args[1])
	}
}
