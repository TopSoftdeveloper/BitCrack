#include "ProgressCrypt.h"

#include <iostream>
#include <map>
#include <string>

static void usage()
{
	std::cerr << "verifier verify <progress.txt>\n";
	std::cerr << "verifier encrypt <progress.txt>\n";
}

static void printField(const std::string &key, const std::map<std::string, std::string> &fields)
{
	std::map<std::string, std::string>::const_iterator it = fields.find(key);
	if(it == fields.end()) {
		return;
	}
	std::cout << key << "=" << it->second << std::endl;
}

static int cmdVerify(const std::string &path)
{
	std::map<std::string, std::string> fields;
	std::string err;
	if(!progressLoadFile(path, fields, err)) {
		std::cerr << err << std::endl;
		return 1;
	}

	bool hashOk = false;
	if(fields.find("hash") == fields.end()) {
		std::cout << "hash: missing" << std::endl;
	} else if(!progressHashMatches(fields, fields["hash"])) {
		std::cout << "hash: invalid" << std::endl;
	} else {
		hashOk = true;
		std::cout << "hash: valid" << std::endl;
	}

	bool decryptOk = true;
	for(std::map<std::string, std::string>::iterator it = fields.begin(); it != fields.end(); ++it) {
		if(it->first == "hash" || it->first == "found" || !progressIsSecretField(it->first)) {
			continue;
		}
		std::string plain;
		if(!progressDecrypt(it->second, plain)) {
			std::cout << it->first << ": decrypt failed" << std::endl;
			decryptOk = false;
		} else {
			std::cout << it->first << "=" << plain << std::endl;
		}
	}

	if(!hashOk || !decryptOk) {
		return 1;
	}
	return 0;
}

static int cmdEncrypt(const std::string &path)
{
	std::map<std::string, std::string> fields;
	std::string err;
	if(!progressLoadFile(path, fields, err)) {
		std::cerr << err << std::endl;
		return 1;
	}

	if(fields.find("start") == fields.end() || fields.find("next") == fields.end() || fields.find("end") == fields.end()) {
		std::cerr << "plaintext progress.txt needs start, next, and end" << std::endl;
		return 1;
	}

	fields.erase("hash");

	for(std::map<std::string, std::string>::iterator it = fields.begin(); it != fields.end(); ++it) {
		if(it->first == "found" || !progressIsSecretField(it->first)) {
			continue;
		}
		if(it->second.compare(0, 5, "enc1:") == 0) {
			std::cerr << it->first << " is already encrypted" << std::endl;
			return 1;
		}
		std::string enc = progressEncrypt(it->second);
		if(enc.empty()) {
			std::cerr << "could not encrypt " << it->first << std::endl;
			return 1;
		}
		it->second = enc;
	}

	fields["hash"] = progressFileHash(fields);

	printField("start", fields);
	printField("next", fields);
	printField("end", fields);
	printField("elapsed", fields);
	printField("stride", fields);
	printField("found", fields);

	for(std::map<std::string, std::string>::const_iterator it = fields.begin(); it != fields.end(); ++it) {
		if(it->first == "hash" || it->first == "found" || it->first == "start" || it->first == "next" || it->first == "end"
			|| it->first == "elapsed" || it->first == "stride") {
			continue;
		}
		std::cout << it->first << "=" << it->second << std::endl;
	}
	std::cout << "hash=" << fields["hash"] << std::endl;
	return 0;
}

int main(int argc, char **argv)
{
	if(argc != 3) {
		usage();
		return 1;
	}

	std::string cmd = argv[1];
	std::string path = argv[2];
	if(cmd == "verify") {
		return cmdVerify(path);
	}
	if(cmd == "encrypt") {
		return cmdEncrypt(path);
	}

	usage();
	return 1;
}
