#include "FoundCrypt.h"

#include <fstream>
#include <iostream>
#include <string>

static void usage()
{
	std::cerr << "verifier-final decrypt <file>\n";
}

static std::string trimLine(const std::string &line)
{
	size_t begin = line.find_first_not_of(" \t\r");
	if(begin == std::string::npos) {
		return "";
	}
	size_t end = line.find_last_not_of(" \t\r");
	return line.substr(begin, end - begin + 1);
}

static int cmdDecrypt(const std::string &path)
{
	std::ifstream in(path.c_str());
	if(!in.is_open()) {
		std::cerr << "Cannot open " << path << std::endl;
		return 1;
	}

	std::string raw;
	int lineNo = 0;
	int records = 0;
	bool ok = true;
	while(std::getline(in, raw)) {
		lineNo++;
		std::string line = trimLine(raw);
		if(line.empty()) {
			continue;
		}
		records++;
		if(line.compare(0, 7, "found1:") != 0) {
			std::cerr << "line " << lineNo << ": not a found1 record" << std::endl;
			ok = false;
			continue;
		}

		std::string plain;
		if(!foundOpen(line, plain)) {
			std::cerr << "line " << lineNo << ": authentication failed" << std::endl;
			ok = false;
			continue;
		}

		std::cout << plain;
		if(plain.empty() || plain[plain.size() - 1] != '\n') {
			std::cout << "\n";
		}
	}

	if(records == 0) {
		std::cerr << "no found1 records" << std::endl;
		return 1;
	}
	return ok ? 0 : 1;
}

int main(int argc, char **argv)
{
	if(argc != 3 || std::string(argv[1]) != "decrypt") {
		usage();
		return 1;
	}
	return cmdDecrypt(argv[2]);
}
