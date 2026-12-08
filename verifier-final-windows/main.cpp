#include "FoundCrypt.h"

#include <iostream>
#include <string>

static void usage()
{
	std::cerr << "verifier-final <ciphertext>\n";
}

static std::string compact(const std::string &in)
{
	std::string out;
	out.reserve(in.size());
	for(size_t i = 0; i < in.size(); i++) {
		char c = in[i];
		if(c == ' ' || c == '\t' || c == '\r' || c == '\n') {
			continue;
		}
		out.push_back(c);
	}
	return out;
}

static bool startsWithFoundPrefix(const std::string &text)
{
	static const char prefix[] = "found1:";
	if(text.size() < 7) {
		return false;
	}
	for(size_t i = 0; i < 7; i++) {
		char c = text[i];
		if(c >= 'A' && c <= 'Z') {
			c = (char)(c - 'A' + 'a');
		}
		if(c != prefix[i]) {
			return false;
		}
	}
	return true;
}

static int decryptString(const std::string &raw)
{
	std::string text = compact(raw);
	if(text.size() >= 6) {
		std::string key = text.substr(0, 6);
		for(size_t i = 0; i < key.size(); i++) {
			if(key[i] >= 'A' && key[i] <= 'Z') {
				key[i] = (char)(key[i] - 'A' + 'a');
			}
		}
		if(key == "found=") {
			text = text.substr(6);
		}
	}
	if(startsWithFoundPrefix(text)) {
		text = text.substr(7);
	}
	if(text.empty() || (text.size() % 2) != 0) {
		std::cerr << "authentication failed" << std::endl;
		return 1;
	}

	std::string plain;
	if(!foundOpen(std::string("found1:") + text, plain)) {
		std::cerr << "authentication failed" << std::endl;
		return 1;
	}

	std::cout << plain;
	if(plain.empty() || plain[plain.size() - 1] != '\n') {
		std::cout << "\n";
	}
	return 0;
}

int main(int argc, char **argv)
{
	if(argc == 2) {
		return decryptString(argv[1]);
	}
	if(argc == 3 && std::string(argv[1]) == "decrypt") {
		return decryptString(argv[2]);
	}
	usage();
	return 1;
}
