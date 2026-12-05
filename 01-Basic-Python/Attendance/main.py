sessions = {
    "جلسه ۱": ["علی", "سارا", "رضا", "مینا", "علی"],   # توجه: «علی» تکراریه
    "جلسه ۲": ["سارا", "مینا", "نیما", "پریسا"],
    "جلسه ۳": ["علی", "سارا", "نیما"],
}

class Session:
    def __init__(self, dic):
        self.dic = dic

    def clean(self):
        dect_f = {}
        for key, value in self.dic.items():
            #print(key)
            list1 = []
            for value in self.dic[key]:
                list1.append(value)
            list1 = set(list1)
            #print(list1)
            #print()
            dect_f[key] = list1
        return dect_f

    def present_in_all(self):
        dic = self.clean()
        result = None
        for key, value in dic.items():
            if result is None:
                result = value
            else:
                result = result.intersection(value)
        return list(result)

    def all_students(self):
        dic = self.clean()
        result = None
        for key, value in dic.items():
            if result is None:
                result = value
            else :
                result = result.union(value)
        return list(result)

    def only_one_session(self):
        result = []
        allstudents = self.all_students()
        for student in allstudents:
            count = 0
            for value in self.dic.values():
                if student in value:
                    count += 1
            if count == 1:
                result.append(student)
        return result

    def attendance_count(self):
        result = {}
        dic = self.clean()
        allstudents = self.all_students()
        for student in allstudents:
            for key, value in dic.items():
                if student in value:
                    result.setdefault(student, []).append(key)
        return result

    def report(self):
        students = self.all_students()
        presentInAll = self.present_in_all()
        onlyStudents = self.only_one_session()
        attendance = self.attendance_count()
        numSessions = len(self.dic.keys())

        print(f'you have {len(presentInAll)} students in your class')
        print(students)
        print(f"you have {numSessions} sessions in your class")
        print(f'{presentInAll} present at all sessions')
        print(f'{onlyStudents} only present in one session')
        print('Present List:')
        for key, value in attendance.items():
            print(f'{key}: {value}')

c1 = Session(sessions)
print(c1.report())



